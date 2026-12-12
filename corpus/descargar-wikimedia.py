"""Wikisource y Wikipedia para el corpus de Librarius (etapa 1), desde los volcados en texto plano que publica la
propia Wikimedia en Hugging Face (wikimedia/wikisource 20231201, wikimedia/wikipedia 20231101; CC BY-SA 3.0 + GFDL).

Lo CC BY-SA y GFDL se descarga solo como registro: no entra a ningún entrenamiento (filtro de `ia/licencias.py`, criterio del 2026-12-10).

Uso:
  py descargar-wikimedia.py wikisource --idiomas es,it,pt
  py descargar-wikimedia.py wikipedia --idiomas es,it,pt --articulos 30000

- Wikisource: cada fila es una página; las páginas de una obra (Obra/Capítulo 1, Obra/Capítulo 2…) se juntan en un
  archivo por obra. Las obras chicas (poemas sueltos, himnos) se juntan en lotes de ~200 000 caracteres.
- Wikipedia: muestra al azar fija (semilla) de artículos de 2000 caracteres o más, en lotes de 500 artículos; baja solo
  los archivos del volcado que hagan falta para llegar a la cantidad pedida.
- Partición por obra (Wikisource) o por lote (Wikipedia, cuyos artículos son independientes).
- Base legal: volcado oficial de Wikimedia, licencia libre (atribución en créditos si se publica el modelo).
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

HF = 'https://huggingface.co'
VERSION = {'wikisource': '20231201', 'wikipedia': '20231101'}
TAM_LOTE_WS = 200_000
ART_POR_LOTE = 500
MIN_ART = 2000
BASE_LEGAL = 'Volcado oficial de Wikimedia; dominio público o CC BY-SA 3.0 + GFDL'


def archivos(proyecto, idioma):
    url = f'{HF}/api/datasets/wikimedia/{proyecto}/tree/main/{VERSION[proyecto]}.{idioma}'
    pedido = urllib.request.Request(url, headers={'User-Agent': comun.AGENTE})
    with urllib.request.urlopen(pedido, timeout=60) as r:
        return sorted(x['path'] for x in json.load(r) if x['path'].endswith('.parquet'))


def bajar_parquet(destino, proyecto, ruta_hf):
    local = destino / 'fuentes' / proyecto / ruta_hf.replace('/', '__')
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        datos = comun.descargar(f'{HF}/datasets/wikimedia/{proyecto}/resolve/main/{ruta_hf}', timeout=600)
        temporal = local.with_suffix('.tmp')
        temporal.write_bytes(datos)
        temporal.replace(local)
    return local


def clave_natural(titulo):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', titulo)]


def nombre_archivo(texto, maximo=80):
    limpio = comun.normalizar(texto).replace(' ', '-')[:maximo].strip('-')
    return limpio or 'sin-titulo'


def wikisource(destino, idioma, manifiesto):
    filas = []
    for ruta_hf in archivos('wikisource', idioma):
        filas += pq.read_table(bajar_parquet(destino, 'wikisource', ruta_hf), columns=['id', 'url', 'title', 'text']).to_pylist()
    obras = defaultdict(list)
    for f in filas:
        if f['text'] and f['text'].strip():
            obras[f['title'].split('/')[0].strip()].append(f)
    ok = 0
    lote, lote_n, lote_titulos = [], 0, []

    def cerrar_lote():
        nonlocal lote, lote_n, lote_titulos, ok
        if not lote:
            return
        id_ = f'wikisource:{idioma}:lote-{lote_n:04d}'
        if not manifiesto.tiene(id_):
            texto = '\n\n\n'.join(lote) + '\n'
            relativa = Path('textos') / 'wikisource' / idioma / 'lotes' / f'lote-{lote_n:04d}.txt'
            sha = comun.guardar_texto(destino / relativa, texto)
            manifiesto.agregar(registro(id_, idioma, f'Obras cortas (lote {lote_n})', relativa, texto, sha,
                                        url=f'https://{idioma}.wikisource.org/', obras=lote_titulos, clave=id_))
            ok += 1
        lote, lote_titulos = [], []
        lote_n += 1

    for titulo in sorted(obras):
        paginas = sorted(obras[titulo], key=lambda f: clave_natural(f['title']))
        texto = '\n\n'.join(p['text'].strip() for p in paginas) + '\n'
        if len(texto) < 3000:
            lote.append(texto.strip())
            lote_titulos.append(titulo)
            if sum(map(len, lote)) >= TAM_LOTE_WS:
                cerrar_lote()
            continue
        id_ = f'wikisource:{idioma}:{paginas[0]["id"]}'
        if manifiesto.tiene(id_):
            continue
        relativa = Path('textos') / 'wikisource' / idioma / f'{paginas[0]["id"]}-{nombre_archivo(titulo)}.txt'
        sha = comun.guardar_texto(destino / relativa, texto)
        manifiesto.agregar(registro(id_, idioma, titulo, relativa, texto, sha, url=paginas[0]['url'],
                                    paginas=len(paginas), clave=f'wikisource|{idioma}|{titulo}'))
        ok += 1
    cerrar_lote()
    return ok


def wikipedia(destino, idioma, manifiesto, cantidad, semilla):
    azar = random.Random(f'{semilla}-{idioma}')
    rutas = archivos('wikipedia', idioma)
    azar.shuffle(rutas)
    elegidos, usados = [], 0
    for ruta_hf in rutas:
        if len(elegidos) >= cantidad:
            break
        tabla = pq.read_table(bajar_parquet(destino, 'wikipedia', ruta_hf), columns=['id', 'url', 'title', 'text'])
        filas = [f for f in tabla.to_pylist() if len(f['text']) >= MIN_ART]
        azar.shuffle(filas)
        elegidos += filas[:cantidad - len(elegidos)]
        usados += 1
    ok = 0
    for n in range(0, len(elegidos), ART_POR_LOTE):
        id_ = f'wikipedia:{idioma}:lote-{n // ART_POR_LOTE:04d}'
        if manifiesto.tiene(id_):
            continue
        grupo = elegidos[n:n + ART_POR_LOTE]
        texto = '\n\n\n'.join(f"{f['title']}\n\n{f['text'].strip()}" for f in grupo) + '\n'
        relativa = Path('textos') / 'wikipedia' / idioma / f'lote-{n // ART_POR_LOTE:04d}.txt'
        sha = comun.guardar_texto(destino / relativa, texto)
        manifiesto.agregar(registro(id_, idioma, f'Artículos de Wikipedia (lote {n // ART_POR_LOTE})', relativa, texto,
                                    sha, url=f'https://{idioma}.wikipedia.org/', articulos=len(grupo), clave=id_))
        ok += 1
    print(f'  wikipedia {idioma}: {len(elegidos)} artículos de {usados} archivos del volcado', flush=True)
    return ok


def registro(id_, idioma, titulo, relativa, texto, sha, url, clave, **extra):
    fuente = id_.split(':')[0]
    r = {'id': id_, 'fuente': fuente.capitalize(), 'url': url, 'idioma': idioma, 'titulo': titulo, 'autores': '',
         'estado': 'ok', 'ruta': relativa.as_posix(), 'caracteres': len(texto), 'sha256': sha,
         'dominio_publico_cr': 'desconocido', 'base_legal': BASE_LEGAL, 'version_volcado': VERSION[fuente],
         'particion': comun.particion(clave), 'fecha': time.strftime('%Y-%m-%d')}
    r.update(extra)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('proyecto', choices=['wikisource', 'wikipedia'])
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--idiomas', default='es,it,pt')
    p.add_argument('--articulos', type=int, default=30000, help='solo Wikipedia: artículos por idioma')
    p.add_argument('--semilla', type=int, default=20261112)
    a = p.parse_args()
    manifiesto = comun.Manifiesto(a.destino, f'manifiesto-{a.proyecto}.jsonl')
    for idioma in [x.strip() for x in a.idiomas.split(',') if x.strip()]:
        if a.proyecto == 'wikisource':
            n = wikisource(a.destino, idioma, manifiesto)
        else:
            n = wikipedia(a.destino, idioma, manifiesto, a.articulos, a.semilla)
        print(f'{a.proyecto} {idioma}: {n} archivos nuevos', flush=True)


if __name__ == '__main__':
    main()
