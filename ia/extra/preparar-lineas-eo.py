"""Líneas de texto para EO1 (chino, japonés, coreano) a partir de los textos de Wikipedia ya descargados. Escribe, como preparar-lineas.py,
  <destino>\\lineas\\<particion>\\<idioma>.txt   (una línea por renglón)
y luego hay que correr  py generador/pozos.py compilar  con LIBRARIUS_ALFABETO=eo1.

Diferencia con preparar-lineas.py: chino y japonés no llevan espacios, así que no sirve textwrap; el párrafo se parte en tramos de 6 a 40 caracteres,
preferiblemente después de un signo de puntuación o de un espacio. Se descartan los tramos con algún signo fuera del alfabeto de EO1 (con el chino
tradicional esto lo saca solo: el alfabeto trae solo caracteres simplificados de GB 2312) y los que casi no tienen letras.

Uso (desde ia/):  LIBRARIUS_ALFABETO=eo1 py extra/preparar-lineas-eo.py [--tope-entrenamiento 600000] [--tope-validacion 20000]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402
from licencias import aceptable_texto  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
CORTE = re.compile(r'[、。，；：！？）」』】》〕\s,;.!?]')


def trozos(parrafo, azar):
    """Tramos de 6 a 40 caracteres, cortados cerca de un signo de puntuación o espacio si lo hay."""
    i = 0
    n = len(parrafo)
    while i < n:
        objetivo = azar.randint(6, 40)
        fin = min(n, i + objetivo)
        if fin < n:
            for k in range(fin, max(i + 5, fin - 8), -1):          # retrocede hasta 8 caracteres buscando un buen corte
                if CORTE.match(parrafo[k - 1]):
                    fin = k
                    break
        yield parrafo[i:fin].strip()
        i = fin


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=DESTINO)
    p.add_argument('--tope-entrenamiento', type=int, default=600_000)
    p.add_argument('--tope-validacion', type=int, default=20_000)
    p.add_argument('--semilla', type=int, default=20261114)
    a = p.parse_args()
    if alfabeto.MODO != 'eo1':
        sys.exit('hay que correr con LIBRARIUS_ALFABETO=eo1')
    azar = random.Random(a.semilla)
    registros = []
    for manifiesto in sorted(a.destino.glob('manifiesto*.jsonl')):       # desde 2026-12-10: todas las fuentes con licencia aceptable (no Wikipedia): MOT, Aozora...
        with open(manifiesto, encoding='utf-8') as f:
            for linea in f:
                r = json.loads(linea)
                if (aceptable_texto(r) and r.get('estado') == 'ok' and r.get('ruta', '').endswith('.txt') and r['idioma'] in alfabeto.IDIOMAS
                        and r.get('particion') in ('entrenamiento', 'validacion')):
                    registros.append(r)
    descartes = Counter()
    for idioma in alfabeto.IDIOMAS:
        por_particion = defaultdict(list)
        for r in registros:
            if r['idioma'] != idioma:
                continue
            for parrafo in (a.destino / r['ruta']).read_text(encoding='utf-8', errors='ignore').split('\n'):
                parrafo = alfabeto.unicodedata.normalize('NFC', parrafo).strip()
                if len(parrafo) < 6:
                    continue
                for t in trozos(parrafo, azar):
                    limpio = alfabeto.limpiar_linea(t)
                    if not limpio or len(limpio) < 4:
                        descartes[idioma + ':fuera_del_alfabeto'] += 1
                        continue
                    if sum(c.isalpha() for c in limpio) < 0.5 * len(limpio):
                        descartes[idioma + ':poca_letra'] += 1
                        continue
                    por_particion[r['particion']].append(limpio)
        for particion, tope in (('entrenamiento', a.tope_entrenamiento), ('validacion', a.tope_validacion)):
            lista = por_particion[particion]
            azar.shuffle(lista)
            lista = lista[:tope]
            carpeta = a.destino / 'lineas' / particion
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / f'{idioma}.txt').write_text('\n'.join(lista) + '\n', encoding='utf-8', newline='\n')
            print(f'{idioma} {particion}: {len(lista)} líneas (de {len(por_particion[particion])})', flush=True)
    print('descartes:', dict(descartes))


if __name__ == '__main__':
    main()
