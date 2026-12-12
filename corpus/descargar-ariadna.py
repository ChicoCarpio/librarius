"""PDF de Ariadna Ediciones (Chile, español) para el corpus de Librarius.

Licencia: su página https://ariadnaediciones.cl/index.php/open-access declara (2026-11-12) acceso abierto desde 2016 con
Creative Commons BY para todo su catálogo, «para cualquier propósito, incluso comercialmente». El robots.txt (estándar de
Joomla) no prohíbe el catálogo ni /images/. Los PDF enlazados a /images/pdf/ se bajan directo, sin filtro anti-robots.

Recorre el catálogo paginado (?start=0,10,20…), junta los enlaces /images/pdf/*.pdf y baja cada uno. 2 s de pausa tras cada
pedido. Se puede cortar y retomar. Partición por libro (nombre del archivo).

Uso: py descargar-ariadna.py [--listar] [--max N]
"""
import argparse
import html
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

BASE = 'https://ariadnaediciones.cl'
CATALOGO = BASE + '/index.php?option=com_content&view=category&layout=blog&id=87&start={}'
PDF = re.compile(r'href="([^"]*?/images/pdf/[^"]+?\.pdf)"', re.I)
TAM_MINIMO_PDF = 50_000
# Archivos de /images/pdf/ que no son libros del catálogo (p. ej. la hoja de una colección).
NO_LIBROS = {'coleccionGCL.pdf'}


def recorrer_catalogo(espera):
    encontrados, vistos_vacios, inicio = {}, 0, 0
    while vistos_vacios < 2 and inicio < 600:
        pagina = comun.descargar(CATALOGO.format(inicio))
        time.sleep(espera)
        nuevos = 0
        for m in PDF.finditer((pagina or b'').decode('utf-8', errors='replace')):
            url = urljoin(BASE, html.unescape(m.group(1)))
            if url not in encontrados and url.rsplit('/', 1)[-1] not in NO_LIBROS:
                encontrados[url] = inicio
                nuevos += 1
        vistos_vacios = vistos_vacios + 1 if nuevos == 0 else 0
        inicio += 10
    return list(encontrados)


def titulo_de(url):
    nombre = url.rsplit('/', 1)[-1][:-4]
    return re.sub(r'(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])', ' ', nombre).replace('_', ' ')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--espera', type=float, default=2.0)
    p.add_argument('--max', type=int, default=0)
    p.add_argument('--listar', action='store_true')
    a = p.parse_args()

    urls = recorrer_catalogo(a.espera)
    print(f'{len(urls)} PDF en el catálogo', flush=True)
    if a.listar:
        for u in urls:
            print(u)
        return
    manifiesto = comun.Manifiesto(a.destino, 'manifiesto-ariadna.jsonl')
    ok = omitidos = 0
    for n, url in enumerate([u for u in urls if not manifiesto.tiene(u)][:a.max or None], 1):
        nombre = url.rsplit('/', 1)[-1]
        registro = {'id': url, 'fuente': 'Ariadna Ediciones', 'url': url, 'idioma': 'es', 'titulo': titulo_de(url),
                    'autores': '', 'licencia': 'https://creativecommons.org/licenses/by/4.0/',
                    'dominio_publico_cr': 'no'}
        try:
            datos = comun.descargar(url, timeout=300)
        except Exception as e:  # red caída: cortar y retomar después
            print(f'  Error de red en {nombre}: {e}. Se corta; volver a correr.', flush=True)
            break
        if datos is None or not datos.startswith(b'%PDF') or len(datos) < TAM_MINIMO_PDF:
            registro.update(estado='omitido', motivo='no se bajó o no es un PDF')
            omitidos += 1
        else:
            relativa = Path('libros') / 'ariadna-ediciones' / 'es' / nombre
            (a.destino / relativa).parent.mkdir(parents=True, exist_ok=True)
            (a.destino / relativa).write_bytes(datos)
            registro.update(estado='ok', ruta=relativa.as_posix(), bytes=len(datos),
                            base_legal='Descarga legal del sitio de la editorial; CC BY declarada en su página open-access',
                            particion=comun.particion(nombre), fecha=time.strftime('%Y-%m-%d'))
            ok += 1
        manifiesto.agregar(registro)
        if n % 25 == 0:
            print(f'  {n}  bien {ok}  omitidos {omitidos}', flush=True)
        time.sleep(a.espera)
    print(f'Listo: bien {ok}, omitidos {omitidos}.', flush=True)


if __name__ == '__main__':
    main()
