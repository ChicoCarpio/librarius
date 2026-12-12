"""Convierte las líneas alineadas de alinear-paginas.py (carpeta lineas/ + lineas.jsonl) en un pozo de líneas reales con el formato de pool_pdf.py
(<destino>/<particion>/imagenes.bin, indice.npy, textos.txt), para mezclarlo en el entrenamiento como se mezcla el de PDF o el gótico.

La partición se decide por LIBRO con la regla estable del proyecto (corpus/comun.py: banco 5 %, validación 5 %, entrenamiento 90 %). Las páginas sueltas
se reparten por su número. Se limpia la etiqueta (puntuación suelta del tramo anterior al principio) y se descartan las líneas dudosas.

Fuente de las líneas: nevmenandr/russian-old-orthography-ocr (Hugging Face; licencia MIT de la recopilación; textos rusos del siglo XIX).
Uso (desde ia/): LIBRARIUS_ALFABETO=ee1 py extra/armar-pozo-ru-antiguo.py --entrada <carpeta de alinear-paginas> --salida <carpeta>
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
sys.path.insert(0, str(IA.parent / 'corpus'))
import alfabeto  # noqa: E402
from comun import particion  # noqa: E402


def limpiar(texto):
    texto = texto.strip()
    texto = re.sub(r'^[\.,;:!?»”“„)\]-]+\s+', '', texto)      # resto de la frase de la línea anterior
    return re.sub(r'\s+', ' ', texto).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--entrada', required=True)
    p.add_argument('--salida', required=True)
    p.add_argument('--parecido-min', type=float, default=85.0)
    p.add_argument('--por-libro', type=int, default=8000, help='tope de líneas por libro (que ninguno domine)')
    p.add_argument('--idioma', default='ru')
    a = p.parse_args()
    entrada, salida = Path(a.entrada), Path(a.salida)
    semilla = np.random.default_rng(7)
    idioma = list(alfabeto.IDIOMAS).index(a.idioma) if a.idioma in alfabeto.IDIOMAS else 0

    por_libro = defaultdict(list)
    for linea in open(entrada / 'lineas.jsonl', encoding='utf-8'):
        r = json.loads(linea)
        origen = r['origen']
        libro = origen.rsplit('-p', 1)[0] if origen[0].isalpha() else 'paginas-sueltas'
        por_libro[libro].append(r)

    cuenta, descartes = Counter(), Counter()
    salidas = {}
    for part in ('entrenamiento', 'validacion', 'banco'):
        carpeta = salida / part
        carpeta.mkdir(parents=True, exist_ok=True)
        salidas[part] = {'bin': open(carpeta / 'imagenes.bin', 'wb'), 'txt': open(carpeta / 'textos.txt', 'w', encoding='utf-8', newline='\n'),
                         'indice': [], 'offset': 0, 'carpeta': carpeta}
    for libro, lista in sorted(por_libro.items()):
        if libro == 'paginas-sueltas':        # cada página es de una obra distinta: se reparte por su identificador
            grupos = defaultdict(list)
            for r in lista:
                grupos[particion(r['origen'])].append(r)
        else:
            grupos = {particion(libro): lista}
        for part, lst in grupos.items():
            if len(lst) > a.por_libro:
                lst = [lst[i] for i in sorted(semilla.choice(len(lst), a.por_libro, replace=False))]
            s = salidas[part]
            for r in lst:
                etiqueta = limpiar(r['texto'])
                if r['parecido'] < a.parecido_min:
                    descartes['parecido'] += 1
                    continue
                if len(etiqueta) < 8:
                    descartes['corta'] += 1
                    continue
                if not set(etiqueta) <= set(alfabeto.ALFABETO) | {' '}:
                    descartes['fuera_del_alfabeto'] += 1
                    continue
                imagen = cv2.imread(str(entrada / 'lineas' / f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE)
                if imagen is None:
                    descartes['sin_imagen'] += 1
                    continue
                s['bin'].write(imagen.tobytes())
                s['txt'].write(etiqueta + '\n')
                s['indice'].append((s['offset'], imagen.shape[0], imagen.shape[1], len(etiqueta), idioma))
                s['offset'] += imagen.size
                cuenta[part] += 1
    for part, s in salidas.items():
        s['bin'].close()
        s['txt'].close()
        np.save(s['carpeta'] / 'indice.npy', np.array(s['indice'], np.int64).reshape(-1, 5))
    print('líneas por partición:', dict(cuenta))
    print('descartes:', dict(descartes))


if __name__ == '__main__':
    main()
