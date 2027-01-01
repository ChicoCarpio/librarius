"""Arma la tabla de cobertura de cada idioma para generador/cobertura.py.

De los pozos de líneas de entrenamiento (<LIBRARIUS_DATOS>\\lineas\\entrenamiento\\<idioma>.txt, los de la familia del modo LIBRARIUS_ALFABETO)
guarda SOLO estadísticas, no texto: cuántas veces aparece cada carácter, cada par de caracteres seguidos (con cuenta >= 3) y, para los idiomas con espacios,
cada palabra (con cuenta >= 2, las 300.000 más frecuentes). Con eso el generador arma cadenas donde los caracteres y pares raros aparecen tanto como los comunes.
Salida: <LIBRARIUS_DATOS>\\cobertura\\<modo>.npz   (son recuentos, no frases).

Uso (desde ia/):  LIBRARIUS_ALFABETO=eo5 py extra/armar-cobertura.py
"""
import os
import collections
import sys
import unicodedata
import time
from pathlib import Path

import numpy as np

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402

DESTINO = Path(os.environ.get('LIBRARIUS_DATOS', 'datos'))
POZOS = Path(os.environ.get('LIBRARIUS_LINEAS', DESTINO / 'lineas')) / 'entrenamiento'
SALIDA = DESTINO / 'cobertura' / f"{alfabeto.MODO}{os.environ.get('LIBRARIUS_COBERTURA', '')}.npz"      # LIBRARIUS_COBERTURA: sufijo
SIN_ESPACIOS = ('zh', 'ja')
MAX_PALABRAS = 300_000


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    codigos = np.array(sorted(ord(c) for c in alfabeto.ALFABETO), dtype=np.uint32)
    tabla = {}
    for idioma in alfabeto.IDIOMAS:
        ruta = POZOS / f'{idioma}.txt'
        if not ruta.exists():
            continue
        t0 = time.time()
        texto = ruta.read_text(encoding='utf-8', errors='ignore')
        cod = np.frombuffer(texto.encode('utf-32-le'), dtype=np.uint32)
        valido = np.isin(cod, codigos)                              # los saltos de línea y lo que no es del alfabeto quedan fuera
        # caracteres
        u, c = np.unique(cod[valido], return_counts=True)
        # Dígitos, puntuación, símbolos y monedas del alfabeto entran SIEMPRE (los que el pozo no trae, con cuenta 1: de los más raros); las letras, solo las que el idioma usa.
        faltan = [ord(ch) for ch in alfabeto.ALFABETO if ord(ch) not in set(u.tolist()) and unicodedata.category(ch)[0] in 'NPS']
        if alfabeto.MODO == 'eo7':          # y el uso común de la norma de cada idioma que sus textos no traen
            vistos = set(u.tolist())
            norma = {'zh': ('gb2312', 16, 55), 'ja': ('euc_jp', 16, 47), 'ko': ('euc_kr', 16, 40)}[idioma]
            faltan += [ord(ch) for ch in alfabeto._norma(*norma) if ord(ch) not in vistos]
        if faltan:
            u, c = np.concatenate([u, np.array(faltan, dtype=u.dtype)]), np.concatenate([c, np.ones(len(faltan), dtype=c.dtype)])
            orden = np.argsort(u)
            u, c = u[orden], c[orden]
        tabla[f'{idioma}_chars'], tabla[f'{idioma}_cc'] = u.astype(np.uint32), c.astype(np.int64)
        # pares seguidos dentro de la misma línea: los dos del alfabeto, uno al lado del otro
        ambos = valido[:-1] & valido[1:]
        a, b = cod[:-1][ambos].astype(np.int64), cod[1:][ambos].astype(np.int64)
        clave, cuenta = np.unique(a * (1 << 21) + b, return_counts=True)
        buenos = cuenta >= 3
        clave, cuenta = clave[buenos], cuenta[buenos]
        tabla[f'{idioma}_pa'], tabla[f'{idioma}_pb'] = (clave >> 21).astype(np.uint32), (clave & ((1 << 21) - 1)).astype(np.uint32)
        tabla[f'{idioma}_pc'] = cuenta.astype(np.int64)
        # palabras (idiomas con espacios): sobre las primeras 600.000 líneas
        if idioma not in SIN_ESPACIOS:
            cuentas = collections.Counter()
            for i, linea in enumerate(texto.split('\n')):
                if i >= 600_000:
                    break
                cuentas.update(p for p in linea.split(' ') if 2 <= len(p) <= 24)
            comunes = [(p, n) for p, n in cuentas.items() if n >= 2]
            comunes.sort(key=lambda x: -x[1])
            comunes = comunes[:MAX_PALABRAS]
            tabla[f'{idioma}_palabras'] = np.array('\n'.join(p for p, _ in comunes) if comunes else '')
            tabla[f'{idioma}_pw'] = np.array([n for _, n in comunes], dtype=np.int64)
        print(f'{idioma}: {len(u)} caracteres, {len(clave)} pares, {len(tabla.get(f"{idioma}_pw", []))} palabras ({time.time() - t0:.0f} s)', flush=True)
    np.savez_compressed(SALIDA, **tabla)
    print('guardado', SALIDA, f'{SALIDA.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
