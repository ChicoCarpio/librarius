"""Convierte los textos del corpus en pozos de líneas por idioma y partición, para el generador de líneas de Librarius.

Lee todos los manifiestos de <LIBRARIUS_DATOS> (solo estado ok y archivos .txt) y escribe
  <destino>/lineas/<particion>/<idioma>.txt      una línea por renglón (UTF-8)
Particiones: entrenamiento y validacion. **El banco no se toca** (es para medir, nunca para entrenar).

- Texto con saltos de línea duros (Gutenberg): cada renglón es una línea de página.
- Texto en párrafos largos: se parte a un ancho al azar de 25 a 110 caracteres.
- Se descartan renglones con signos fuera del alfabeto (alfabeto.py), con poca letra, o que parecen índices/tablas de puntos.
- Tope por idioma y partición, con muestreo al azar fijo (semilla), para no dejar que un idioma grande se coma al resto.

Uso: py preparar-lineas.py [--tope-entrenamiento 2000000] [--tope-validacion 30000]
"""
import os
import argparse
import json
import random
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alfabeto  # noqa: E402
from licencias import aceptable_texto  # noqa: E402

DESTINO = Path(os.environ.get('LIBRARIUS_DATOS', 'datos'))
IDIOMAS = alfabeto.IDIOMAS                       # con LIBRARIUS_ALFABETO=ee1 y --solo-nuevos, solo los idiomas nuevos de EE1
PARTICIONES = ('entrenamiento', 'validacion')


def registros(destino):
    for ruta in sorted(destino.glob('manifiesto*.jsonl')):
        with open(ruta, encoding='utf-8') as f:
            for linea in f:
                if linea.strip():
                    r = json.loads(linea)
                    if aceptable_texto(r) and r.get('estado') == 'ok' and r.get('ruta', '').endswith('.txt'):
                        yield r


def buena(linea, azar):
    letras = sum(c.isalpha() for c in linea)
    digitos = sum(c.isdigit() for c in linea)
    if '....' in linea or '____' in linea or 'gutenberg' in linea.lower():      # avisos y marca de Project Gutenberg
        return False
    if letras >= 0.5 * len(linea):
        return True
    return digitos >= 0.5 * len(linea) and azar.random() < 0.1  # algunas líneas de cifras, no todas


def lineas_de(texto, azar):
    # Un renglón de más de 130 caracteres es un párrafo (noticias, DGT-TM): se parte a ancho variable; los renglones duros de página pasan tal cual.
    for p in texto.split('\n'):
        if len(p) > 130:
            yield from textwrap.wrap(p, width=azar.randint(25, 110), break_long_words=False)
        else:
            yield p


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=DESTINO)
    p.add_argument('--tope-entrenamiento', type=int, default=2_000_000)
    p.add_argument('--tope-validacion', type=int, default=30_000)
    p.add_argument('--semilla', type=int, default=20261112)
    p.add_argument('--solo-nuevos', action='store_true', help='EE1: preparar solo los idiomas nuevos (no se tocan los pozos de los 6 de E4); exige LIBRARIUS_ALFABETO=ee1')
    p.add_argument('--idiomas', default='', help='lista separada por comas: prepara solo esos idiomas (p. ej. los cirílicos con LIBRARIUS_ALFABETO=ec1)')
    p.add_argument('--salida', default='lineas', help='carpeta de salida dentro del destino')
    a = p.parse_args()
    if a.solo_nuevos and not alfabeto.EN_EE1:
        sys.exit('--solo-nuevos exige LIBRARIUS_ALFABETO=ee1')
    idiomas = alfabeto.IDIOMAS_NUEVOS_EE1 if a.solo_nuevos else IDIOMAS
    if a.idiomas:
        idiomas = tuple(a.idiomas.split(','))
    azar = random.Random(a.semilla)
    registros_validos = [r for r in registros(a.destino) if r['idioma'] in idiomas and r.get('particion') in PARTICIONES]
    # Un idioma sin ningún texto de validación (pocos archivos: ru, mk en EE1) aparta el 8 % de los archivos (mínimo 2) del entrenamiento:
    # así se mide con textos que el entrenamiento no vio (no con renglones vecinos de los mismos).
    con_validacion = {r['idioma'] for r in registros_validos if r['particion'] == 'validacion'}
    a_validacion = set()
    for idioma in sorted({r['idioma'] for r in registros_validos} - con_validacion):
        propios = sorted(r['ruta'] for r in registros_validos if r['idioma'] == idioma and r['particion'] == 'entrenamiento')
        a_validacion.update(azar.sample(propios, min(max(2, round(0.08 * len(propios))), max(0, len(propios) - 1))))
        print(f'{idioma}: sin textos de validación, se apartan {len(a_validacion)} archivos del entrenamiento', flush=True)
    pozos = defaultdict(list)
    vistas, descartadas = Counter(), Counter()
    por_fuente = Counter()
    for r in registros(a.destino):
        if r['idioma'] not in idiomas or r.get('particion') not in PARTICIONES:
            continue
        ruta = a.destino / r['ruta']
        if not ruta.exists():
            continue
        clave = ('validacion' if r['ruta'] in a_validacion else r['particion'], r['idioma'])
        for linea in lineas_de(ruta.read_text(encoding='utf-8', errors='replace'), azar):
            vistas[clave] += 1
            limpia = alfabeto.limpiar_linea(linea)
            if limpia is None or len(limpia) < 3 or len(limpia) > 160 or not buena(limpia, azar):
                descartadas[clave] += 1
                continue
            pozos[clave].append(limpia)
            por_fuente[(r['fuente'], r['idioma'])] += 1
    for (particion, idioma), lista in sorted(pozos.items()):
        tope = a.tope_entrenamiento if particion == 'entrenamiento' else a.tope_validacion
        if len(lista) > tope:
            lista = azar.sample(lista, tope)
        salida = a.destino / a.salida / particion / f'{idioma}.txt'
        salida.parent.mkdir(parents=True, exist_ok=True)
        salida.write_text('\n'.join(lista) + '\n', encoding='utf-8', newline='\n')
        malas = descartadas[(particion, idioma)]
        print(f'{particion:14} {idioma}: {len(lista):>9} líneas ({malas / max(1, vistas[(particion, idioma)]):.0%} descartadas)')
    print('Líneas buenas por fuente e idioma (antes del tope):')
    for k, v in sorted(por_fuente.items()):
        print(f'  {k[0]:28} {k[1]}: {v}')


if __name__ == '__main__':
    main()
