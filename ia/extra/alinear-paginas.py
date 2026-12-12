"""Saca líneas reales de entrenamiento de páginas escaneadas que traen su texto corregido (sin marcas de línea), como el conjunto
nevmenandr/russian-old-orthography-ocr (ruso anterior a 1918). Cada página se pasa por Versus (detector de líneas) y Librarius; la lectura, aunque
tenga errores, sirve de ancla para encontrar en el texto verdadero el tramo que corresponde a cada línea. Se queda solo con las líneas cuya lectura se
parece mucho al tramo; la ETIQUETA que se guarda es el texto verdadero (no la lectura).

Uso (desde ia/): LIBRARIUS_ALFABETO=ee1 LIBRARIUS_ALTO=24 py extra/alinear-paginas.py --reconocedor EE2 --entrada <carpeta> --salida <carpeta> [--limite N]
  <entrada> tiene pares <nombre>_page_image_N.png + <nombre>_page_text_N.txt (una página) y/o libros pdf/<libro>.pdf + txt/<libro>.txt
Salida: <salida>/lineas/<id>.png (24 px de alto, como las ve el modelo) y <salida>/lineas.jsonl {id, texto, lectura, parecido, origen}
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
sys.path.insert(0, str(IA / 'versus'))
import alfabeto  # noqa: E402
from leer_pagina import Lector  # noqa: E402

PARECIDO_MIN = 80.0          # % mínimo de parecido entre la lectura y el tramo del texto verdadero
VENTANA = 6000               # cuánto texto verdadero se mira por delante para colocar la primera línea de una página
ADMITIDOS = set(alfabeto.ALFABETO) | {' '}


def normalizar_verdad(texto):
    texto = texto.replace('­', '')
    return re.sub(r'\s+', ' ', texto).strip()


def alinear_pagina(lineas, verdad, puntero):
    """lineas: [{'texto', 'recorte'}] en orden de lectura. Devuelve ([(linea, etiqueta, parecido)], nuevo_puntero)."""
    buenas = []
    ptr = puntero
    primera = True
    for l in lineas:
        lectura = l['texto'].strip()
        if len(lectura) < 6:
            continue
        ventana = verdad[ptr:ptr + (VENTANA if primera else 4 * len(lectura) + 80)]
        r = fuzz.partial_ratio_alignment(lectura, ventana)
        if r is None or r.score < PARECIDO_MIN:
            continue
        tramo = ventana[r.dest_start:r.dest_end]
        # El tramo debe medir casi lo mismo que la lectura (si no, el ancla cayó mal).
        if not 0.8 * len(lectura) <= len(tramo) <= 1.25 * len(lectura):
            continue
        etiqueta = tramo.strip()
        if lectura.endswith('-') and not etiqueta.endswith('-'):
            etiqueta += '-'                  # palabra partida al final de la línea: en la imagen lleva guion y en el texto no
        if lectura.startswith('-') or not set(etiqueta) <= ADMITIDOS:
            ptr += r.dest_end
            primera = False
            continue
        buenas.append((l, etiqueta, r.score))
        ptr += r.dest_end
        primera = False
    return buenas, ptr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reconocedor', default='EE2')
    p.add_argument('--versus', default='D1')
    p.add_argument('--entrada', required=True)
    p.add_argument('--salida', required=True)
    p.add_argument('--unir', type=float, default=1.6, help='hueco máximo entre trozos de una misma línea, en cajas de alto (Versus usa 0,3)')
    p.add_argument('--limite', type=int, default=0, help='máximo de páginas (0 = todas)')
    p.add_argument('--libros', action='store_true', help='procesar también los libros pdf/')
    a = p.parse_args()
    entrada, salida = Path(a.entrada), Path(a.salida)
    (salida / 'lineas').mkdir(parents=True, exist_ok=True)
    lector = Lector(IA / 'entrenamientos' / a.reconocedor / 'mejor.pt', IA / 'versus' / 'entrenamientos' / a.versus / 'mejor.pt')
    # Con tipos antiguos y texto justificado Versus parte las líneas en palabras sueltas; con unir=1,6 las junta (probado en una página de nevmenandr).
    lineas_originales = lector.lineas
    lector.lineas = lambda gris, *args, **kw: lineas_originales(gris, unir=a.unir)

    trabajos = []        # (origen, imagen_gris, verdad_normalizada, puntero_compartido_id)
    paginas_sueltas = sorted(entrada.rglob('*_page_image_*.png'))
    stats = {'paginas': 0, 'lineas_detectadas': 0, 'lineas_buenas': 0}
    n = 0
    # Reanudar: lo que ya tiene líneas en la salida no se vuelve a procesar (la última obra que quedó a medias se da por hecha).
    hechas = set()
    ruta_jsonl = salida / 'lineas.jsonl'
    if ruta_jsonl.exists():
        for linea in open(ruta_jsonl, encoding='utf-8'):
            o = json.loads(linea)['origen']
            hechas.add(o.rsplit('-p', 1)[0] if '-p' in o and not o.startswith(tuple('0123456789')) else o)
            n += 1
    salida_jsonl = open(ruta_jsonl, 'a', encoding='utf-8')

    def procesar(origen, gris, verdad, puntero):
        nonlocal n
        r = lector.leer(gris)
        lineas = []
        relleno = int(np.percentile(gris, 80))
        for l in r['lineas']:
            lineas.append({'texto': l.get('texto', ''), 'recorte': lector.recortar(gris, l, False, relleno)})
        buenas, puntero = alinear_pagina(lineas, verdad, puntero)
        stats['paginas'] += 1
        stats['lineas_detectadas'] += len(lineas)
        stats['lineas_buenas'] += len(buenas)
        for l, etiqueta, score in buenas:
            n += 1
            ident = f'{origen}-{n:07d}'
            cv2.imwrite(str(salida / 'lineas' / f'{ident}.png'), l['recorte'])
            salida_jsonl.write(json.dumps({'id': ident, 'texto': etiqueta, 'lectura': l['texto'], 'parecido': round(score, 1), 'origen': origen}, ensure_ascii=False) + '\n')
        return puntero

    for img in paginas_sueltas[:a.limite or None]:
        txt = img.with_name(img.name.replace('_page_image_', '_page_text_').replace('.png', '.txt'))
        if not txt.exists():
            continue
        if img.stem in hechas:
            continue
        gris = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        procesar(img.stem, gris, normalizar_verdad(txt.read_text(encoding='utf-8')), 0)
    if a.libros:
        import pypdfium2 as pdfium
        for pdf in sorted((entrada / 'books-pdf-plaintext' / 'pdf').glob('*.pdf')):
            txt = pdf.parent.parent / 'txt' / (pdf.stem + '.txt')
            if not txt.exists():
                continue
            if pdf.stem[:30] in hechas:
                continue
            verdad = normalizar_verdad(txt.read_text(encoding='utf-8'))
            doc = pdfium.PdfDocument(str(pdf))
            puntero = 0
            vacias = 0
            for k in range(len(doc)):
                if a.limite and stats['paginas'] >= a.limite:
                    break
                imagen = doc[k].render(scale=2.0).to_numpy()
                gris = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY) if imagen.ndim == 3 else imagen
                antes = stats['lineas_buenas']
                puntero = procesar(f'{pdf.stem[:30]}-p{k + 1}', gris, verdad, puntero)
                vacias = 0 if stats['lineas_buenas'] > antes else vacias + 1
                # Se acabó el texto, o hace 12 páginas seguidas que nada encaja (portadas finales, anexos, texto perdido): se deja el libro.
                if puntero >= len(verdad) - 80 or vacias >= (12 if puntero else 40):     # al principio (portada, prólogo) se aguanta más
                    print(f'  {pdf.stem[:30]}: se deja en la página {k + 1} (puntero {puntero}/{len(verdad)}, vacías {vacias})', flush=True)
                    break
    salida_jsonl.close()
    print(json.dumps(stats))
    if stats['lineas_detectadas']:
        print(f"líneas buenas: {100 * stats['lineas_buenas'] / stats['lineas_detectadas']:.1f} % de las detectadas")


if __name__ == '__main__':
    main()
