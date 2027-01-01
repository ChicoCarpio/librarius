"""Pozo de líneas reales de PDF (lo escribe preparar-lineas-pdf.py), leído con memmap para que lo compartan los procesos del entrenamiento.

PoolPDF('entrenamiento').muestra(rng, largo_centro) -> (recorte uint8 en escala de grises, texto)
Las líneas se eligen con un largo de texto parecido al pedido, para que el lote no necesite mucho relleno de ancho.
"""
import os
from pathlib import Path

import numpy as np

DESTINO = Path(os.environ.get('LIBRARIUS_LINEAS_PDF', os.environ.get('LIBRARIUS_DATOS', 'datos') + '/lineas-pdf'))
ANCHO_CUBETA = 6      # caracteres


class PoolPDF:
    def __init__(self, particion, destino=DESTINO):
        carpeta = destino / particion
        self.disponible = (carpeta / 'indice.npy').exists()
        if not self.disponible:
            return
        self.indice = np.load(carpeta / 'indice.npy')                       # offset, alto, ancho, largo_texto, idioma
        self.datos = np.memmap(carpeta / 'imagenes.bin', dtype=np.uint8, mode='r')
        self.textos = (carpeta / 'textos.txt').read_text(encoding='utf-8').split('\n')[:-1]
        assert len(self.textos) == len(self.indice), 'textos e índice no coinciden'
        largos = self.indice[:, 3]
        self.cubetas = {}
        for c in range(0, int(largos.max()) // ANCHO_CUBETA + 1):
            ids = np.flatnonzero((largos // ANCHO_CUBETA) == c)
            if len(ids):
                self.cubetas[c] = ids

    def __len__(self):
        return len(self.indice) if self.disponible else 0

    def linea(self, i):
        offset, alto, ancho = (int(v) for v in self.indice[i][:3])
        return np.array(self.datos[offset:offset + alto * ancho]).reshape(alto, ancho), self.textos[i]

    def muestra(self, rng, largo_centro=None):
        if largo_centro is None:
            i = int(rng.integers(len(self.indice)))
        else:
            c = int(largo_centro) // ANCHO_CUBETA
            cercanas = [k for k in (c, c - 1, c + 1) if k in self.cubetas]
            if not cercanas:
                i = int(rng.integers(len(self.indice)))
            else:
                ids = self.cubetas[cercanas[int(rng.integers(len(cercanas)))]]
                i = int(ids[int(rng.integers(len(ids)))])
        return self.linea(i)
