"""Tesis de HAL (Francia) con licencia abierta para el corpus de Librarius.

Lista las tesis por la API de HAL (api.archives-ouvertes.fr/search/) filtrando por la licencia de cada documento (campo
licence_s): CC BY 4.0, CC0 y Licence Ouverte Etalab 2.0 (desde 2026-12-10 ya no CC BY-SA ni la marca PDM: criterios legales). Se excluyen BY-NC, BY-ND y la
«licencia de autorización de HAL» (que no es CC). Luego baja el PDF principal (hal.science/<id>/document).

Decisión del usuario (2026-11-13): se ignora la regla de robots.txt de HAL (que prohíbe /search/ a los robots); la lista
se pide por páginas, un pedido cada 2 s. Los documentos son de licencia abierta. NO se evade ningún filtro anti-robots: si
HAL responde 403 o 429 varias veces seguidas, el programa se detiene.

Uso: py descargar-hal.py [--listar] [--max N] [--idiomas fr,en,pt,es,it,de]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

API = 'https://api.archives-ouvertes.fr/search/'
LICENCIAS = [
    'https://creativecommons.org/licenses/by/4.0/',
    'https://creativecommons.org/publicdomain/zero/1.0/',
    'https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf',
]
CAMPOS = 'halId_s,fileMain_s,title_s,language_s,licence_s,authFullName_s,producedDateY_i'
BLOQUEOS_SEGUIDOS_MAX = 3


def pagina(licencia, inicio, filas=100):
    """Una página de tesis con una licencia (consulta simple: la combinada con OR dio 0 resultados el 2026-11-13)."""
    parametros = [('q', '*:*'), ('fq', 'docType_s:THESE'), ('fq', f'licence_s:"{licencia}"'),
                  ('fl', CAMPOS), ('rows', filas), ('start', inicio), ('wt', 'json')]
    url = API + '?' + urllib.parse.urlencode(parametros)
    pedido = urllib.request.Request(url, headers={'User-Agent': comun.AGENTE})
    with urllib.request.urlopen(pedido, timeout=90) as r:
        return json.load(r)['response']


def listar(espera):
    documentos, vistos = [], set()
    for licencia in LICENCIAS:
        inicio, total = 0, None
        while True:
            r = pagina(licencia, inicio)
            total = r['numFound']
            for d in r['docs']:
                if d.get('fileMain_s') and d['halId_s'] not in vistos:      # solo los que tienen archivo principal
                    vistos.add(d['halId_s'])
                    documentos.append(d)
            inicio += len(r['docs'])
            time.sleep(espera)
            if not r['docs'] or inicio >= total:
                break
        print(f'  {licencia}: {total} tesis, {len(documentos)} acumuladas con archivo', flush=True)
    return documentos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--espera', type=float, default=2.0)
    p.add_argument('--max', type=int, default=0)
    p.add_argument('--idiomas', default='fr,en,pt,es,it,de')
    p.add_argument('--listar', action='store_true')
    a = p.parse_args()
    idiomas = set(x.strip() for x in a.idiomas.split(','))
    todos = listar(a.espera)
    documentos = [d for d in todos if (d.get('language_s') or [''])[0] in idiomas]
    print(f'{len(todos)} tesis abiertas con archivo; {len(documentos)} en los idiomas pedidos', flush=True)
    if a.listar:
        print(Counter((d.get('language_s') or ['?'])[0] for d in documentos))
        return
    manifiesto = comun.Manifiesto(a.destino, 'manifiesto-hal.jsonl')
    ok = omitidos = bloqueos = 0
    pendientes = [d for d in documentos if not manifiesto.tiene('hal:' + d['halId_s'])][:a.max or None]
    for n, d in enumerate(pendientes, 1):
        idioma = d['language_s'][0]
        # HAL da la dirección del portal de cada universidad (hal.univ-xxx.fr), lenta o caída a veces; la canónica de hal.science funciona.
        url = f"https://hal.science/{d['halId_s']}/document"
        registro = {'id': 'hal:' + d['halId_s'], 'fuente': 'HAL', 'url': url, 'url_portal': d['fileMain_s'], 'idioma': idioma,
                    'titulo': (d.get('title_s') or [''])[0], 'autores': '; '.join(d.get('authFullName_s') or []),
                    'licencia': d['licence_s'], 'anio': d.get('producedDateY_i'), 'dominio_publico_cr': 'no'}
        datos = None
        try:
            datos = comun.descargar(url, intentos=3, espera_error=10, timeout=300)
            bloqueos = 0
        except urllib.error.HTTPError as e:
            registro['motivo'] = f'HTTP {e.code}'
            if e.code in (403, 429):
                bloqueos += 1
                if bloqueos >= BLOQUEOS_SEGUIDOS_MAX:
                    print(f'  HAL respondió {e.code} {bloqueos} veces seguidas: se detiene (no se evade). Volver a correr más tarde.', flush=True)
                    break
        except Exception as e:  # red caída: cortar y retomar después
            print(f'  Error de red en {d["halId_s"]}: {e}. Se corta; volver a correr.', flush=True)
            break
        if not datos or not datos.startswith(b'%PDF') or len(datos) < 50_000:
            registro.update(estado='omitido', motivo=registro.get('motivo', 'no se bajó o no es un PDF'))
            omitidos += 1
        else:
            carpeta = a.destino / 'libros' / 'hal' / idioma
            carpeta.mkdir(parents=True, exist_ok=True)
            nombre = d['halId_s'] + '.pdf'
            (carpeta / nombre).write_bytes(datos)
            registro.update(estado='ok', ruta=f'libros/hal/{idioma}/{nombre}', bytes=len(datos),
                            base_legal='Descarga legal de HAL; licencia abierta declarada por documento (licence_s)',
                            particion=comun.particion(d['halId_s']), fecha=time.strftime('%Y-%m-%d'))
            ok += 1
        manifiesto.agregar(registro)
        if n % 25 == 0:
            print(f'  {n}/{len(pendientes)}  bien {ok}  omitidos {omitidos}', flush=True)
        time.sleep(a.espera)
    print(f'Listo: bien {ok}, omitidos {omitidos}.', flush=True)


if __name__ == '__main__':
    main()
