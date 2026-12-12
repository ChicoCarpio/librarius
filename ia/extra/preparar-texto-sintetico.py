"""Convierte el texto escrito por un modelo de lenguaje (<LIBRARIUS_DATOS>/extra/texto-sintetico/<idioma>/*.txt) en un pozo de líneas
(<destino>/<idioma>.txt + .idx.npy) que generador/pozos.py mezcla con el corpus real cuando LIBRARIUS_MEZCLA_SINTETICA > 0 (solo en el entrenamiento).
Los párrafos se parten a un ancho al azar de 25 a 110 caracteres (como preparar-lineas.py); se descartan líneas con signos fuera del alfabeto o con poca letra.

Uso (desde ia/): LIBRARIUS_ALFABETO=ee1 py extra/preparar-texto-sintetico.py [--idiomas nl,sv,et,lt]
"""
import argparse
import random
import sys
import textwrap
from pathlib import Path

import numpy as np

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402

ORIGEN = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/extra/texto-sintetico')
DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/extra/texto-sintetico-lineas')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--idiomas', default='nl,sv,et,lt')
    a = p.parse_args()
    admitidos = set(alfabeto.ALFABETO) | {' '}
    azar = random.Random(20261114)
    DESTINO.mkdir(parents=True, exist_ok=True)
    for idioma in a.idiomas.split(','):
        lineas, descartadas, raros = [], 0, {}
        for f in sorted((ORIGEN / idioma).glob(f'{idioma}-*.txt')):
            for parrafo in f.read_text(encoding='utf-8').split('\n'):
                parrafo = ' '.join(parrafo.split())
                if not parrafo:
                    continue
                trozos = textwrap.wrap(parrafo, width=azar.randint(25, 110), break_long_words=False) if len(parrafo) > 130 else [parrafo]
                for t in trozos:
                    fuera = set(t) - admitidos
                    if fuera or len(t) < 6 or sum(c.isalpha() for c in t) < 0.5 * len(t):
                        descartadas += 1
                        for c in fuera:
                            raros[c] = raros.get(c, 0) + 1
                        continue
                    lineas.append(t)
        datos = ('\n'.join(lineas) + '\n').encode('utf-8')
        (DESTINO / f'{idioma}.txt').write_bytes(datos)
        arr = np.frombuffer(datos, np.uint8)
        fines = np.flatnonzero(arr == 10)
        inicios = np.concatenate(([0], fines[:-1] + 1))
        np.save(DESTINO / f'{idioma}.idx.npy', np.stack([inicios, fines], 1).astype(np.int64))
        print(f'{idioma}: {len(lineas)} líneas ({len(datos) / 1e3:.0f} KB), {descartadas} descartadas; signos fuera del alfabeto: {dict(sorted(raros.items(), key=lambda x: -x[1])[:12])}')


if __name__ == '__main__':
    main()
