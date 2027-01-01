"""Cadenas de cobertura para el entrenamiento de Librarius.

En vez de frases, cadenas donde cada carácter y cada par de caracteres seguidos aparece con el mismo peso (o con peso ∝ 1/cuenta^alfa): los raros se ven tanto
como los comunes. Tres modos, todos con las estadísticas que arma extra/armar-cobertura.py (recuentos, no texto):
  num: números, signos, símbolos y monedas (todos los del alfabeto), con cifras, separadores, fechas, paréntesis y mezclas con letras raras.
  car: caracteres al azar (peso ∝ 1/cuenta^alfa); en los idiomas con espacios se parten en «palabras» de 2 a 9 letras.
  par: un paseo por los pares observados: el siguiente carácter se elige entre los que siguieron al actual en los textos (peso ∝ 1/cuenta^alfa).
  pal: palabras reales poco frecuentes (cuenta >= 2), peso ∝ 1/cuenta^alfa (solo idiomas con espacios).
Todo sale del alfabeto de la familia: no entra ningún carácter fuera de él.
"""
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alfabeto  # noqa: E402

TABLAS = Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/cobertura')
SIN_ESPACIOS = ('zh', 'ja')


def _acumulado(pesos):
    c = np.cumsum(pesos, dtype=np.float64)
    return c / c[-1]


def _elegir(cum, rng, n=None):
    return np.searchsorted(cum, rng.random() if n is None else rng.random(n))


class Cobertura:
    def __init__(self, ruta=None, alfa=0.8):
        ruta = Path(ruta) if ruta else TABLAS / f"{alfabeto.MODO}{os.environ.get('LIBRARIUS_COBERTURA', '')}.npz"
        datos = np.load(ruta, allow_pickle=False)
        self.alfa = alfa
        self.idiomas, self.t = [], {}
        for idioma in alfabeto.IDIOMAS:
            if f'{idioma}_chars' not in datos.files:
                continue
            chars = datos[f'{idioma}_chars']
            cc = datos[f'{idioma}_cc'].astype(np.float64)
            t = {'chars': np.array([chr(int(x)) for x in chars]), 'cum_car': _acumulado(cc ** -alfa)}
            pa, pb, pc = datos[f'{idioma}_pa'], datos[f'{idioma}_pb'], datos[f'{idioma}_pc'].astype(np.float64)
            if len(pa):
                t['cum_par'] = _acumulado(pc ** -alfa)
                t['pa'], t['pb'] = pa, pb
                orden = np.argsort(pa, kind='stable')
                pa_o, pb_o, pc_o = pa[orden], pb[orden], pc[orden]
                inicios = np.flatnonzero(np.r_[True, pa_o[1:] != pa_o[:-1]])
                fines = np.r_[inicios[1:], len(pa_o)]
                t['sigue'] = {int(pa_o[i]): (pb_o[i:j], _acumulado(pc_o[i:j] ** -alfa)) for i, j in zip(inicios, fines)}
            if f'{idioma}_palabras' in datos.files and len(datos[f'{idioma}_pw']):
                t['palabras'] = str(datos[f'{idioma}_palabras']).split('\n')
                t['cum_pal'] = _acumulado(datos[f'{idioma}_pw'].astype(np.float64) ** -alfa)
            letras = [ch for ch in t['chars'] if unicodedata.category(ch)[0] == 'L']
            t['letras'] = np.array(letras) if letras else t['chars']
            t['digitos'] = [ch for ch in t['chars'] if unicodedata.category(ch) == 'Nd']
            t['digitos_ascii'] = [ch for ch in t['digitos'] if ch.isascii()] or t['digitos']
            t['signos'] = np.array([ch for ch in t['chars'] if unicodedata.category(ch)[0] in 'PS'])        # puntuación, símbolos y monedas (todo el alfabeto)
            self.t[idioma] = t
            self.idiomas.append(idioma)

    def disponible(self, idioma):
        return idioma in self.t

    def _car(self, idioma, rng, n):
        t = self.t[idioma]
        letras = t['chars'][_elegir(t['cum_car'], rng, n)]
        if idioma in SIN_ESPACIOS:
            return ''.join(letras)
        salida, k = [], 0
        while k < n:
            largo = int(rng.integers(2, 10))
            salida.append(''.join(letras[k:k + largo]))
            k += largo
        return ' '.join(salida)

    def _par(self, idioma, rng, n):
        t = self.t[idioma]
        if 'pa' not in t:
            return self._car(idioma, rng, n)
        i = _elegir(t['cum_par'], rng)
        salida = [chr(int(t['pa'][i])), chr(int(t['pb'][i]))]
        actual = int(t['pb'][i])
        while len(salida) < n:
            sig = t['sigue'].get(actual)
            if sig is None:
                actual = ord(t['chars'][_elegir(t['cum_car'], rng)])
            else:
                actual = int(sig[0][_elegir(sig[1], rng)])
            salida.append(chr(actual))
        return ''.join(salida)

    def _pal(self, idioma, rng, n):
        t = self.t[idioma]
        if 'palabras' not in t:
            return self._par(idioma, rng, n)
        salida, largo = [], 0
        while largo < n:
            p = t['palabras'][_elegir(t['cum_pal'], rng)]
            salida.append(p)
            largo += len(p) + 1
        return ' '.join(salida)

    def _num(self, idioma, rng, n):
        """Números, signos y símbolos: cifras con separadores, porcentajes, monedas, paréntesis, fechas, fracciones y mezclas con letras (solo con lo que trae el alfabeto)."""
        t = self.t[idioma]
        digitos = t['digitos_ascii'] if (rng.random() < 0.85 or not t['digitos']) else t['digitos']
        signos = t['signos']
        if not len(digitos) or not len(signos):
            return self._car(idioma, rng, n)
        partes, largo = [], 0
        while largo < n:
            u = rng.random()
            if u < 0.40:                                               # número: 1 a 8 cifras, a veces con separador de miles o decimal
                cifras = ''.join(digitos[int(i)] for i in rng.integers(len(digitos), size=int(rng.integers(1, 9))))
                if len(cifras) > 3 and rng.random() < 0.5:
                    sep = ['.', ',', ' ', "'"][int(rng.integers(4))]
                    cifras = cifras[:-3] + sep + cifras[-3:]
                if rng.random() < 0.3:
                    cifras += ['%', '‰', '°', '€', '$', '₡'][int(rng.integers(6))]
                parte = cifras
            elif u < 0.60:                                             # un signo suelto o varios (puntuación, símbolos, monedas)
                parte = ''.join(signos[int(i)] for i in rng.integers(len(signos), size=int(rng.integers(1, 4))))
            elif u < 0.70:                                             # fecha, hora o fracción
                d = lambda k: ''.join(digitos[int(i)] for i in rng.integers(len(digitos), size=k))
                parte = [d(2) + '/' + d(2) + '/' + d(4), d(2) + ':' + d(2), d(1) + '/' + d(1), d(4) + '-' + d(2) + '-' + d(2)][int(rng.integers(4))]
            elif u < 0.85:                                             # entre paréntesis, comillas o corchetes
                interior = ''.join(t['letras'][int(i)] for i in rng.integers(len(t['letras']), size=int(rng.integers(1, 6))))
                a, b = [('(', ')'), ('[', ']'), ('«', '»'), ('“', '”'), ('"', '"')][int(rng.integers(5))]
                parte = a + interior + b
            else:                                                      # una palabra corta de letras raras mezclada con las cifras
                parte = ''.join(t['letras'][int(rng.integers(len(t['letras'])))] for _ in range(int(rng.integers(1, 5))))
            partes.append(parte)
            largo += len(parte) + 1
        sep = '' if idioma in SIN_ESPACIOS and rng.random() < 0.5 else ' '
        return sep.join(partes)

    def cadena(self, idioma, rng, largo):
        """Una cadena de cobertura de entre largo[0] y largo[1] caracteres (recortada sin dejar espacios en las puntas)."""
        n = int(rng.integers(max(2, largo[0]), max(3, largo[1]) + 1))
        u = rng.random()
        con_espacios = idioma not in SIN_ESPACIOS
        if u < 0.30:
            texto = self._car(idioma, rng, n)
        elif u < 0.55:
            texto = self._par(idioma, rng, n)
        elif u < 0.75 and con_espacios:
            texto = self._pal(idioma, rng, n)
        else:
            texto = self._num(idioma, rng, n)
        texto = texto[:n].strip()
        return ' '.join(texto.split()) if con_espacios else texto
