"""Libros de OpenStax con licencia CC BY 4.0 (corpus de Librarius).

La API pública (openstax.org/apps/cms/api/v2/pages/?type=books.Book) da la licencia de cada libro. Solo se bajan los que
dicen CC BY 4.0 (sin NC, sin ND): hoy 38 (4 vigentes y 34 ediciones retiradas o descontinuadas) de 129.
El robots.txt de openstax.org (consultado el 2026-12-11) no restringe la API (/apps/cms/api/v2/) para ningún agente: solo
excluye al robot GPTBot de /books/, que este programa no usa ni imita. Los PDF se piden a assets.openstax.org. Un pedido
cada 2 s, sin evadir filtros.

Uso: py descargar-openstax.py [--listar] [--max N]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

API = 'https://openstax.org/apps/cms/api/v2/pages/'
ESTADOS_OK = ('live', 'retired', 'deprecated')


def json_de(url):
    pedido = urllib.request.Request(url, headers={'User-Agent': comun.AGENTE})
    with urllib.request.urlopen(pedido, timeout=60) as r:
        return json.load(r)


def libros_cc_by(espera):
    lista = json_de(API + '?type=books.Book&limit=200')['items']
    salida = []
    for it in lista:
        d = json_de(f'{API}{it["id"]}/')
        time.sleep(espera)
        url_pdf = d.get('high_resolution_pdf_url') or d.get('pdf_url')
        if (d.get('license_url') or '').endswith('/by/4.0/') and d.get('book_state') in ESTADOS_OK and url_pdf:
            salida.append({'id': it['id'], 'titulo': d['title'], 'estado': d['book_state'], 'url': url_pdf,
                           'licencia': d['license_url'], 'isbn': d.get('print_isbn_13') or d.get('digital_isbn_13') or ''})
    return salida


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--espera', type=float, default=2.0)
    p.add_argument('--max', type=int, default=0)
    p.add_argument('--listar', action='store_true')
    a = p.parse_args()
    libros = libros_cc_by(a.espera)
    print(f'{len(libros)} libros CC BY 4.0', flush=True)
    if a.listar:
        for l in libros:
            print(f'  {l["estado"]:10} {l["titulo"]}')
        return
    manifiesto = comun.Manifiesto(a.destino, 'manifiesto-openstax.jsonl')
    ok = omitidos = 0
    for n, l in enumerate([x for x in libros if not manifiesto.tiene('openstax:' + str(x['id']))][:a.max or None], 1):
        registro = {'id': 'openstax:' + str(l['id']), 'fuente': 'OpenStax', 'url': l['url'], 'titulo': l['titulo'],
                    'autores': '', 'licencia': l['licencia'], 'estado_libro': l['estado'], 'isbn': l['isbn'],
                    'dominio_publico_cr': 'no'}
        try:
            datos = comun.descargar(l['url'], timeout=600)
        except urllib.error.HTTPError as e:
            datos = None
            registro['motivo'] = f'HTTP {e.code}'
        except Exception as e:  # red caída: cortar y retomar después
            print(f'  Error de red en {l["titulo"]}: {e}. Se corta; volver a correr.', flush=True)
            break
        if not datos or not datos.startswith(b'%PDF') or len(datos) < 50_000:
            registro.update(estado='omitido', motivo=registro.get('motivo', 'no se bajó o no es un PDF'))
            omitidos += 1
        else:
            nombre = f'{l["id"]}.pdf'
            carpeta = a.destino / 'libros' / 'openstax'
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / nombre).write_bytes(datos)
            try:  # idioma por el texto de unas páginas del medio del libro
                pdf = pdfium.PdfDocument(str(carpeta / nombre))
                texto = ' '.join(pdf[k].get_textpage().get_text_bounded() for k in range(min(len(pdf) - 1, 30), min(len(pdf), 40)))
                idioma = comun.idioma_real(texto) or 'en'
            except Exception:
                idioma = 'en'
            registro.update(estado='ok', idioma=idioma, ruta=f'libros/openstax/{nombre}', bytes=len(datos),
                            base_legal='Descarga legal; CC BY 4.0 declarada por OpenStax en su API',
                            particion=comun.particion(l['titulo']), fecha=time.strftime('%Y-%m-%d'))
            ok += 1
        manifiesto.agregar(registro)
        print(f'  {n}: {l["titulo"]} -> {registro["estado"]}', flush=True)
        time.sleep(a.espera)
    print(f'Listo: bien {ok}, omitidos {omitidos}.', flush=True)


if __name__ == '__main__':
    main()
