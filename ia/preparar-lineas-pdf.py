"""Recortes de líneas REALES de PDF digitales, con su texto exacto, para entrenar Librarius (E2 en adelante).

Misma extracción que el banco de pruebas (pdf_lineas.py), pero con los PDF de las particiones «entrenamiento» y «validacion» (nunca «banco»):
Firenze University Press, Ca' Foscari, Ariadna, OpenStax y HAL. De cada libro se toman unas páginas al azar, se dibujan a 200 DPI y se
recorta cada línea con 8 px de margen (con restos de las líneas vecinas, como en un recorte real). Escribe en
  <destino>/lineas-pdf/<particion>/  imagenes.bin (recortes en escala de grises, uno tras otro), indice.npy, textos.txt, procesados.json
Los recortes se guardan sin degradar; el entrenamiento les aplica los defectos de escáner al vuelo.

Incremental: un libro ya procesado se salta (sirve para sumar los de HAL cuando terminen de bajar). --rehacer borra y empieza de cero.
Uso: py preparar-lineas-pdf.py [--paginas 5] [--max-por-libro 80] [--procesos 14] [--rehacer]
"""
import os
import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / 'corpus'))
import alfabeto  # noqa: E402
from comun import idioma_real  # noqa: E402
from pdf_lineas import DPI, LIGADURAS, MARGEN, es_escaneada, lineas_de_pagina  # noqa: E402
from licencias import aceptable  # noqa: E402

DESTINO = Path(os.environ.get('LIBRARIUS_DATOS', 'datos'))
MANIFIESTOS = ('manifiesto-editoriales.jsonl', 'manifiesto-ariadna.jsonl', 'manifiesto-openstax.jsonl', 'manifiesto-hal.jsonl')
IDIOMAS = ('es', 'en', 'fr', 'de', 'it', 'pt')
ALTO_MAX = 64


def libro_a_lineas(argumentos):
    """Trabajo de un proceso: un libro -> lista de (bytes del recorte, alto, ancho, texto, idioma). Devuelve (id, lista, motivo_si_fallo)."""
    ruta, id_, paginas, max_por_libro, semilla = argumentos
    azar = random.Random(f'{semilla}-{id_}')
    salida = []
    try:
        pdf = pdfium.PdfDocument(str(ruta))
        n = len(pdf)
        if n < 8:
            return id_, [], 'muy corto'
        intentos = list(range(3, n - 2))
        azar.shuffle(intentos)
        hechas = 0
        escala = DPI / 72
        for k in intentos[:paginas * 4]:
            if hechas >= paginas or len(salida) >= max_por_libro:
                break
            pagina = pdf[k]
            if alfabeto.CON_SIMBOLOS_V6 and es_escaneada(pagina):      # el texto es de otro OCR, con errores
                continue
            lineas = lineas_de_pagina(pagina, escala, volados=alfabeto.CON_SIMBOLOS_V6)
            idioma = idioma_real(' '.join(t for t, _ in lineas))
            if idioma not in IDIOMAS or len(lineas) < 12:
                continue
            imagen = np.asarray(pagina.render(scale=escala, grayscale=True).to_numpy())
            if imagen.ndim == 3:
                imagen = imagen[:, :, 0]
            buenas = []
            for texto, (x0, y0, x1, y1) in lineas:
                limpio = alfabeto.limpiar_linea(texto.translate(LIGADURAS).replace(chr(0xad), '-'))
                caja = (max(0, int(x0) - MARGEN), max(0, int(y0) - MARGEN), min(imagen.shape[1], int(x1) + MARGEN), min(imagen.shape[0], int(y1) + MARGEN))
                if limpio and len(limpio) >= 5 and caja[2] - caja[0] >= 40 and caja[3] - caja[1] >= 14 and (y1 - y0) >= 14:
                    buenas.append((limpio, caja))
            azar.shuffle(buenas)
            for texto, caja in buenas[:30]:
                recorte = imagen[caja[1]:caja[3], caja[0]:caja[2]]
                if recorte.shape[0] > ALTO_MAX:
                    recorte = cv2.resize(recorte, (max(8, round(recorte.shape[1] * ALTO_MAX / recorte.shape[0])), ALTO_MAX), interpolation=cv2.INTER_AREA)
                salida.append((recorte.tobytes(), recorte.shape[0], recorte.shape[1], texto, idioma))
            if buenas:
                hechas += 1
        return id_, salida[:max_por_libro], None if salida else 'sin páginas utilizables'
    except Exception as e:                                       # un PDF roto no detiene el resto
        return id_, [], f'{type(e).__name__}: {str(e)[:60]}'


def libros(destino):
    por_particion = {'entrenamiento': [], 'validacion': []}
    for manifiesto in MANIFIESTOS:
        ruta = destino / manifiesto
        if not ruta.exists():
            continue
        for linea in open(ruta, encoding='utf-8'):
            r = json.loads(linea)
            if aceptable(r) and r.get('estado') == 'ok' and r.get('ruta', '').endswith('.pdf') and r.get('particion') in por_particion:
                por_particion[r['particion']].append((destino / r['ruta'], r['id']))
    return por_particion


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=DESTINO)
    p.add_argument('--paginas', type=int, default=5)
    p.add_argument('--max-por-libro', type=int, default=80)
    p.add_argument('--procesos', type=int, default=14)
    p.add_argument('--semilla', type=int, default=20261113)
    p.add_argument('--rehacer', action='store_true')
    p.add_argument('--salida', default='lineas-pdf', help='carpeta de salida dentro del destino (lineas-pdf-t1: con superíndices y subíndices en la etiqueta)')
    p.add_argument('--orden', type=Path, default=None, help='JSON {particion: [id de libro…]}: escribe los libros en ese orden y sale idéntico byte a byte (extra/orden-lineas-pdf.py lo saca de una carpeta)')
    a = p.parse_args()
    if __name__ != '__main__':
        return
    for particion, lista in libros(a.destino).items():
        carpeta = a.destino / a.salida / particion
        carpeta.mkdir(parents=True, exist_ok=True)
        archivo_procesados = carpeta / 'procesados.json'
        if a.rehacer:
            for f in carpeta.glob('*'):
                f.unlink()
        procesados = set(json.loads(archivo_procesados.read_text(encoding='utf-8'))) if archivo_procesados.exists() else set()
        indice_viejo = np.load(carpeta / 'indice.npy') if (carpeta / 'indice.npy').exists() else np.zeros((0, 5), np.int64)
        pendientes = [(ruta, id_, a.paginas, a.max_por_libro, a.semilla) for ruta, id_ in lista if id_ not in procesados]
        if a.orden:
            lugar = {id_: k for k, id_ in enumerate(json.loads(a.orden.read_text(encoding='utf-8'))[particion])}
            pendientes.sort(key=lambda x: lugar.get(x[1], len(lugar)))
        print(f'{particion}: {len(lista)} libros, {len(pendientes)} por procesar', flush=True)
        nuevos, motivos, t0 = [], Counter(), time.time()
        offset = (carpeta / 'imagenes.bin').stat().st_size if (carpeta / 'imagenes.bin').exists() else 0
        with open(carpeta / 'imagenes.bin', 'ab') as binario, open(carpeta / 'textos.txt', 'a', encoding='utf-8', newline='\n') as textos, mp.Pool(a.procesos) as pool:
            for hecho, (id_, lineas, motivo) in enumerate(pool.imap(libro_a_lineas, pendientes, chunksize=1), 1):
                for datos, alto, ancho, texto, idioma in lineas:
                    binario.write(datos)
                    textos.write(texto + '\n')
                    nuevos.append((offset, alto, ancho, len(texto), IDIOMAS.index(idioma)))
                    offset += len(datos)
                procesados.add(id_)
                if motivo:
                    motivos[motivo] += 1
                if hecho % 100 == 0:
                    print(f'  {hecho}/{len(pendientes)}  {len(nuevos)} líneas  {time.time() - t0:.0f} s', flush=True)
        indice = np.concatenate([indice_viejo, np.array(nuevos, np.int64).reshape(-1, 5)])
        np.save(carpeta / 'indice.npy', indice)
        archivo_procesados.write_text(json.dumps(sorted(procesados)), encoding='utf-8')
        idiomas = Counter(IDIOMAS[i] for i in indice[:, 4])
        print(f'{particion}: {len(indice)} líneas en total ({(carpeta / "imagenes.bin").stat().st_size / 1e9:.2f} GB); por idioma {dict(idiomas)}; omitidos {dict(motivos)}', flush=True)


if __name__ == '__main__':
    main()
