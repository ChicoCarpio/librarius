"""Pozos de líneas de texto por idioma, leídos con memmap (los procesos del entrenamiento comparten el archivo en disco
en vez de cargar millones de cadenas cada uno).

  py pozos.py compilar         crea <idioma>.idx.npy junto a cada lineas/<particion>/<idioma>.txt
Los .txt los escribe ia/preparar-lineas.py.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alfabeto  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/lineas')
DESTINO_SINTETICO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/extra/texto-sintetico-lineas')    # texto escrito por un modelo de lenguaje (ver extra/preparar-texto-sintetico.py)
MEZCLA_SINTETICA = float(os.environ.get('LIBRARIUS_MEZCLA_SINTETICA', '0'))                          # parte de las líneas de esos idiomas que sale de ahí (0 = nada, como antes)
IDIOMAS = alfabeto.IDIOMAS                       # los 6 de E4; con LIBRARIUS_ALFABETO=e5, también los 23 nuevos


def compilar(destino=DESTINO):
    for particion in ('entrenamiento', 'validacion'):
        for idioma in IDIOMAS:
            txt = destino / particion / f'{idioma}.txt'
            if not txt.exists():
                continue
            datos = np.fromfile(txt, dtype=np.uint8)
            fines = np.flatnonzero(datos == 10)
            inicios = np.concatenate(([0], fines[:-1] + 1))
            indice = np.stack([inicios, fines], axis=1).astype(np.int64)
            np.save(destino / particion / f'{idioma}.idx.npy', indice)
            print(f'{particion:14} {idioma}: {len(indice)} líneas')


class Pozo:
    def __init__(self, particion, idiomas=IDIOMAS, destino=DESTINO):
        self.datos, self.indice = {}, {}
        for idioma in idiomas:
            txt = destino / particion / f'{idioma}.txt'
            idx = destino / particion / f'{idioma}.idx.npy'
            if txt.exists() and idx.exists():
                self.datos[idioma] = np.memmap(txt, dtype=np.uint8, mode='r')
                self.indice[idioma] = np.load(idx, mmap_mode='r')
        self.idiomas = list(self.datos)
        self.extra, self.extra_indice = {}, {}
        if particion == 'entrenamiento' and MEZCLA_SINTETICA > 0:
            for idioma in idiomas:
                txt, idx = DESTINO_SINTETICO / f'{idioma}.txt', DESTINO_SINTETICO / f'{idioma}.idx.npy'
                if txt.exists() and idx.exists():
                    self.extra[idioma] = np.memmap(txt, dtype=np.uint8, mode='r')
                    self.extra_indice[idioma] = np.load(idx, mmap_mode='r')

    def cantidad(self, idioma):
        return len(self.indice[idioma])

    def linea(self, idioma, rng):
        if idioma in self.extra and rng.random() < MEZCLA_SINTETICA:
            inicio, fin = self.extra_indice[idioma][int(rng.integers(len(self.extra_indice[idioma])))]
            return bytes(self.extra[idioma][inicio:fin]).decode('utf-8')
        indice = self.indice[idioma]
        inicio, fin = indice[int(rng.integers(len(indice)))]
        return bytes(self.datos[idioma][inicio:fin]).decode('utf-8')


if __name__ == '__main__':
    if sys.argv[1:] == ['compilar']:
        compilar()
    else:
        print(__doc__)
