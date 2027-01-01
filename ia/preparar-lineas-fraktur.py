"""Líneas REALES de letra gótica de OCR-D-GT-VD-SBB (CC BY 4.0; imágenes PDM 1.0; obras de 1509 a 1827) en el formato del pozo de PDF (pool_pdf.py).

Lee <destino>/gt-fraktur/OCR-D-GT-VD-SBB.zip (PAGE-XML + TIF por obra) sin descomprimirlo y escribe <destino>/lineas-fraktur/<particion>/.
La partición es por OBRA con la regla estable del proyecto. La transcripción diplomática pasa a la convención de Librarius (ſ -> s, ꝛ -> r…).
Atribución: Konstantin Baierer, Maria Federbusch, Mike Gerber, Jörg Lehmann y Clemens Neudecker, Staatsbibliothek zu Berlin – Preußischer
Kulturbesitz, doi 10.5281/zenodo.17395956, https://creativecommons.org/licenses/by/4.0/ .
Uso: LIBRARIUS_ALFABETO=e8 py preparar-lineas-fraktur.py
"""
import os
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent / 'corpus')]
import alfabeto  # noqa: E402
from comun import particion  # noqa: E402

DESTINO = Path(os.environ.get('LIBRARIUS_DATOS', 'datos'))
IDIOMAS = ('es', 'en', 'fr', 'de', 'it', 'pt')
ALTO_MAX, MARGEN, DE = 64, 3, IDIOMAS.index('de')
# Ligaduras y abreviaturas de MUFI (zona de uso privado) que usa la transcripción, deducidas de las palabras donde salen
MUFI = str.maketrans({'\uf502': 'ch', '\ueada': 'st', '\ueba2': 'si', '\ue72b': 'ü', '\ueba6': 'ss', '\uf4f9': 'll', '\ue42c': 'ä', '\ue644': 'ö',
                      '\ueec4': 'ck', '\ueedc': 'tz', '\ueec5': 'ct', '\ueba7': 'ssi', '\ueba5': 'sp', '\uf534': 'us', '\uf533': 'is',
                      '\uf535': 'qu', '\ue8bf': 'que', '\uf50d': 'que', '\uf532': 'um', '\uf537': 'ta', '\uf500': 'ä', 'ĳ': 'ij'})

COMPUESTOS = {'a\u0364': 'ä', 'o\u0364': 'ö', 'u\u0364': 'ü', 'A\u0364': 'Ä', 'O\u0364': 'Ö', 'U\u0364': 'Ü',
              'e\u0364': 'e', 'ů': 'u', 'Ů': 'U'}
SIMPLES = str.maketrans({'ſ': 's', 'ꝛ': 'r', 'ʒ': 'z', 'Ʒ': 'Z', '⸗': '-', '⹀': '=', '—': '—', '‒': '–', '‑': '-',
                         'ꝰ': 'us', 'ꝯ': 'con', '℞': 'R', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
                         '\u0303': '', '\u0304': '', '\u0306': '', '\u0307': '', '\u0308': '\u0308', '\u030a': '', '\u0364': ''})


def normalizar(texto):
    for a, b in COMPUESTOS.items():
        texto = texto.replace(a, b)
    texto = unicodedata.normalize('NFC', texto).translate(SIMPLES)
    return unicodedata.normalize('NFC', texto)


def lineas(xml):
    """(puntos, texto) de cada TextLine; el texto es el de la línea, no el de sus palabras."""
    for linea in ET.fromstring(xml).iter():
        if not linea.tag.endswith('}TextLine'):
            continue
        puntos = texto = None
        for hijo in linea:
            if hijo.tag.endswith('}Coords'):
                puntos = np.array([p.split(',') for p in hijo.get('points', '').split()], np.int32)
            elif hijo.tag.endswith('}TextEquiv') and texto is None:
                texto = next((u.text for u in hijo if u.tag.endswith('}Unicode')), None)
        if puntos is not None and len(puntos) > 2 and texto:
            yield puntos, texto.strip()


def main():
    salida = {}
    for part in ('entrenamiento', 'validacion', 'banco'):
        carpeta = DESTINO / 'lineas-fraktur' / part
        carpeta.mkdir(parents=True, exist_ok=True)
        salida[part] = {'bin': open(carpeta / 'imagenes.bin', 'wb'), 'txt': open(carpeta / 'textos.txt', 'w', encoding='utf-8', newline='\n'),
                        'indice': [], 'offset': 0, 'carpeta': carpeta}
    desconocidos, cuenta, obras = Counter(), Counter(), Counter()
    with zipfile.ZipFile(DESTINO / 'gt-fraktur' / 'OCR-D-GT-VD-SBB.zip') as z:
        nombres = set(z.namelist())
        for nombre in sorted(n for n in nombres if n.endswith('.xml') and '/OCR-D-GT-PAGE' in n):
            obra, archivo = nombre.split('/')[0], nombre.split('/')[-1]
            imagen = f"{obra}/OCR-D-IMG/{archivo.replace('OCR-D-GT-PAGE', 'OCR-D-IMG').replace('.xml', '.tif')}"
            if imagen not in nombres:
                cuenta['página sin imagen'] += 1
                continue
            pagina = cv2.imdecode(np.frombuffer(z.read(imagen), np.uint8), cv2.IMREAD_GRAYSCALE)
            if pagina is None:
                cuenta['imagen ilegible'] += 1
                continue
            part = particion(obra)
            s = salida[part]
            for puntos, texto in lineas(z.read(nombre)):
                texto = normalizar(texto.translate(MUFI))
                limpio = alfabeto.limpiar_linea(texto)
                if not limpio or len(limpio) < 5:
                    cuenta['línea descartada'] += 1
                    desconocidos.update(c for c in texto if c != ' ' and c not in alfabeto.CARACTER_A_INDICE)
                    continue
                x, y, w, h = cv2.boundingRect(puntos)
                recorte = pagina[max(0, y - MARGEN):y + h + MARGEN, max(0, x - MARGEN):x + w + MARGEN]
                if recorte.shape[0] < 10 or recorte.shape[1] < 30:
                    continue
                if recorte.shape[0] > ALTO_MAX:
                    recorte = cv2.resize(recorte, (max(8, round(recorte.shape[1] * ALTO_MAX / recorte.shape[0])), ALTO_MAX), interpolation=cv2.INTER_AREA)
                s['bin'].write(recorte.tobytes())
                s['txt'].write(limpio + '\n')
                s['indice'].append((s['offset'], recorte.shape[0], recorte.shape[1], len(limpio), DE))
                s['offset'] += recorte.shape[0] * recorte.shape[1]
                cuenta[part] += 1
                obras[(obra, part)] += 1
    for s in salida.values():
        s['bin'].close()
        s['txt'].close()
        np.save(s['carpeta'] / 'indice.npy', np.array(s['indice'], np.int64).reshape(-1, 5))
    print(dict(cuenta))
    print('obras:', Counter(p for _, p in obras))
    print('signos fuera del alfabeto:', [(c, hex(ord(c)), n) for c, n in desconocidos.most_common(25)])


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
