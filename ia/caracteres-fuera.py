"""Qué caracteres frecuentes del corpus quedan fuera del alfabeto de Librarius (para decidir si hay que ampliarlo).

Uso: py caracteres-fuera.py [es|it|pt|en|fr|de ...]
"""
import json
import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alfabeto as A  # noqa: E402

D = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
idiomas = sys.argv[1:] or ['es', 'it', 'pt']
random.seed(5)
cuenta, total = Counter(), 0
for manifiesto in sorted(D.glob('manifiesto*.jsonl')):
    for linea in open(manifiesto, encoding='utf-8'):
        r = json.loads(linea)
        if (r.get('estado') != 'ok' or r['idioma'] not in idiomas or r.get('particion') != 'entrenamiento'
                or not r['ruta'].endswith('.txt') or random.random() > 0.02):
            continue
        texto = (D / r['ruta']).read_text(encoding='utf-8', errors='replace')[:30000]
        texto = unicodedata.normalize('NFC', texto).translate(A._SUSTITUCIONES)
        total += len(texto)
        for ch in texto:
            if ch != '\n' and ch not in A.CARACTER_A_INDICE:
                cuenta[ch] += 1
print(f'{total} caracteres revisados, {sum(cuenta.values())} fuera del alfabeto ({sum(cuenta.values()) / max(1, total):.2%})')
for ch, v in cuenta.most_common(40):
    print(f'{ch!r:8} U+{ord(ch):04X} {unicodedata.name(ch, "?"):45} {v}')
