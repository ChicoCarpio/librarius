"""PDF (y EPUB) de libros de acceso abierto, bajados de la propia editorial (corpus de Librarius, etapa 1).

Por qué de la editorial y no de OAPEN: los PDF de OAPEN están detrás de un filtro anti-robots (Anubis) y su robots.txt
pide 10 s entre pedidos; no se evade. La lista de libros SÍ sale del catálogo CSV de OAPEN (fuentes/oapen/
OAPENLibrary.csv, metadatos CC0), que trae la licencia y el DOI de cada libro; el PDF se pide a la editorial.

Lo CC BY-SA y GFDL se descarga solo como registro: no entra a ningún entrenamiento (filtro de `ia/licencias.py`, criterio del 2026-12-10).

Editoriales soportadas (probadas el 2026-11-12; sin robots.txt que lo prohíba):
  - Firenze University Press (DOI 10.36253): página books.fupress.com con «Download PDF» y «Download EPUB».
  - Edizioni Ca' Foscari (DOI 10.30687): página con el PDF en /media/pdf/books/.

Uso:
  py descargar-editoriales.py --listar
  py descargar-editoriales.py --idiomas es,it,pt
  py descargar-editoriales.py --max 20            prueba corta

Reglas: solo licencias CC BY, CC BY-SA, CC0 y dominio público (fuera NC y ND); solo libros completos (dc.type = book:
los capítulos duplican el texto del libro); un hilo por editorial con 2 s de pausa tras cada pedido; se puede cortar y
retomar; partición por libro (ISBN).
"""
import argparse
import csv
import html
import queue
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

csv.field_size_limit(10 ** 8)
LIBRES = ('/by/', 'by-sa', 'zero', 'publicdomain')
IDIOMA_OAPEN = {'es': 'spa', 'it': 'ita', 'pt': 'por', 'fr': 'fre', 'de': 'ger', 'en': 'eng'}
EDITORIALES = {'10.36253': 'Firenze University Press', '10.30687': "Edizioni Ca' Foscari"}
TAM_MINIMO_PDF = 50_000
ENLACE = re.compile(r'href="([^"]+)"[^>]*>\s*(?:<[^>]+>\s*)*([^<]*)', re.I)


def leer_catalogo(destino, idiomas):
    ruta = Path(destino) / 'fuentes' / 'oapen' / 'OAPENLibrary.csv'
    if not ruta.exists():
        sys.exit(f'Falta {ruta} (catálogo de OAPEN: https://memo.oapen.org/file/oapen/OAPENLibrary.csv).')
    por_codigo = {IDIOMA_OAPEN[i]: i for i in idiomas}
    libros = []
    with open(ruta, encoding='utf-8-sig', newline='') as f:
        for fila in csv.DictReader(f):
            licencia = fila['BITSTREAM_License'].lower()
            doi = fila['oapen.identifier.doi'].strip().replace('https://doi.org/', '')
            if (fila['dc.type'] == 'book' and fila['dc.language'].lower() in por_codigo
                    and any(k in licencia for k in LIBRES) and doi.split('/')[0] in EDITORIALES):
                libros.append({'doi': doi, 'idioma': por_codigo[fila['dc.language'].lower()],
                               'titulo': fila['dc.title'], 'autores': fila['dc.contributor.author'],
                               'licencia': fila['BITSTREAM_License'], 'isbn': fila['BITSTREAM_ISBN'],
                               'anio': fila['dc.date.issued'], 'editorial': EDITORIALES[doi.split('/')[0]],
                               'uri_oapen': fila['dc.identifier.uri'],
                               'temas': fila['dc.subject.classification.description']})
    return libros


def absoluta(base, enlace):
    return urllib_join(base, html.unescape(enlace))


def urllib_join(base, enlace):
    from urllib.parse import urljoin
    return urljoin(base, enlace)


def enlaces_de(pagina, base):
    return [(absoluta(base, m.group(1)), m.group(2).strip()) for m in ENLACE.finditer(pagina)]


def buscar_archivos(libro, pedir):
    """(url_pagina, url_pdf, url_epub o None). Lanza ValueError si la página no tiene PDF."""
    doi_url = 'https://doi.org/' + libro['doi']
    cuerpo, url_final = pedir(doi_url, con_pausa=False, devolver_url=True)
    if cuerpo is None:
        raise ValueError('el DOI no resuelve')
    pagina = cuerpo.decode('utf-8', errors='replace')
    enlaces = enlaces_de(pagina, url_final)
    if libro['editorial'] == 'Firenze University Press':
        pdf = next((u for u, t in enlaces if '/files/pdf/' in u and 'download pdf' in t.lower()), None)
        epub = next((u for u, t in enlaces if '/files/epub/' in u and 'download epub' in t.lower()), None)
    else:
        isbn = re.sub(r'\D', '', libro['isbn'])
        candidatos = [u for u, _ in enlaces if '/media/pdf/books/' in u and u.lower().endswith('.pdf')]
        pdf = next((u for u in candidatos if isbn and isbn in u), candidatos[0] if len(candidatos) == 1 else None)
        epub = None
    if not pdf:
        raise ValueError('la página no trae el PDF del libro completo')
    return url_final, pdf, epub


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--idiomas', default='es,it,pt')
    p.add_argument('--espera', type=float, default=2.0, help='segundos tras cada pedido a una editorial')
    p.add_argument('--max', type=int, default=0, help='tope de libros por editorial (0 = todos; para probar)')
    p.add_argument('--listar', action='store_true')
    a = p.parse_args()
    idiomas = [x.strip() for x in a.idiomas.split(',') if x.strip()]
    libros = leer_catalogo(a.destino, idiomas)

    if a.listar:
        for k, v in sorted(Counter((l['editorial'], l['idioma']) for l in libros).items()):
            print(f'{k[0]:28} {k[1]}: {v} libros')
        print('total', len(libros))
        return

    manifiesto = comun.Manifiesto(a.destino, 'manifiesto-editoriales.jsonl')
    colas = {e: queue.Queue() for e in EDITORIALES.values()}
    for libro in libros:
        if not manifiesto.tiene('doi:' + libro['doi']):
            colas[libro['editorial']].put(libro)
    candado = threading.Lock()
    cuenta = Counter()
    parar = threading.Event()
    total = sum(c.qsize() for c in colas.values())
    print(f'Pendientes: {total}', flush=True)

    def trabajador(editorial, cola):
        hechos = 0

        def pedir(url, con_pausa=True, devolver_url=False):
            import urllib.request
            pedido = urllib.request.Request(url, headers={'User-Agent': comun.AGENTE})
            try:
                with urllib.request.urlopen(pedido, timeout=300) as r:
                    datos, url_final = r.read(), r.geturl()
            except urllib.error.HTTPError as e:
                datos, url_final = (None, url) if e.code in (403, 404, 410) else (_relanzar(e), url)
            if con_pausa:
                time.sleep(a.espera)
            return (datos, url_final) if devolver_url else datos

        while not parar.is_set():
            try:
                libro = cola.get_nowait()
            except queue.Empty:
                return
            if a.max and hechos >= a.max:
                return
            hechos += 1
            registro = {'id': 'doi:' + libro['doi'], 'fuente': libro['editorial'], 'idioma': libro['idioma'],
                        'titulo': libro['titulo'], 'autores': libro['autores'], 'licencia': libro['licencia'],
                        'isbn': libro['isbn'], 'anio': libro['anio'], 'temas': libro['temas'],
                        'uri_oapen': libro['uri_oapen'], 'dominio_publico_cr': 'no'}
            try:
                url_pagina, url_pdf, url_epub = buscar_archivos(libro, pedir)
                pdf = pedir(url_pdf)
                if pdf is None or not pdf.startswith(b'%PDF') or len(pdf) < TAM_MINIMO_PDF:
                    raise ValueError('el PDF no se bajó o no es un PDF')
                base = Path('libros') / re.sub(r'[^A-Za-z0-9]+', '-', libro['editorial']).strip('-').lower() / libro['idioma']
                nombre = re.sub(r'[^A-Za-z0-9]+', '-', libro['doi']).strip('-')
                (a.destino / base).mkdir(parents=True, exist_ok=True)
                (a.destino / base / f'{nombre}.pdf').write_bytes(pdf)
                registro.update(estado='ok', url=url_pdf, url_pagina=url_pagina, ruta=(base / f'{nombre}.pdf').as_posix(),
                                bytes=len(pdf))
                if url_epub:
                    epub = pedir(url_epub)
                    if epub and epub[:2] == b'PK':
                        (a.destino / base / f'{nombre}.epub').write_bytes(epub)
                        registro['ruta_epub'] = (base / f'{nombre}.epub').as_posix()
                registro.update(
                    base_legal=f"Descarga legal de la editorial, acceso abierto ({libro['licencia']})",
                    particion=comun.particion(f"{libro['isbn']}|{libro['titulo']}"), fecha=time.strftime('%Y-%m-%d'))
                resultado = 'ok'
            except ValueError as e:
                registro.update(estado='omitido', motivo=str(e))
                resultado = 'omitidos'
            except Exception as e:  # red caída: cortar y retomar después, sin marcar el libro
                print(f'  Error de red en {libro["doi"]} ({editorial}): {e}. Se corta; volver a correr.', flush=True)
                parar.set()
                return
            with candado:
                manifiesto.agregar(registro)
                cuenta[resultado] += 1
                if sum(cuenta.values()) % 25 == 0:
                    print(f'  {sum(cuenta.values())}/{total}  bien {cuenta["ok"]}  omitidos {cuenta["omitidos"]}', flush=True)

    hilos = [threading.Thread(target=trabajador, args=(e, c)) for e, c in colas.items()]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    print(f'Listo: bien {cuenta["ok"]}, omitidos {cuenta["omitidos"]}.', flush=True)


def _relanzar(e):
    raise e


if __name__ == '__main__':
    main()
