"""Índice de tipografías para renderizar texto de entrenamiento (OFL y Apache de google/fonts).

Recorre <LIBRARIUS_DATOS>\\tipografias\\google-fonts\\{ofl,apache}, lee la categoría de cada familia en su
METADATA.pb y comprueba con fontTools que la fuente tenga TODOS los signos que Librarius necesita (letras con tilde, ñ, ç, ß,
¿ ¡ « » comillas y cifras). Una fuente a la que le falte un signo se descarta entera: dibujaría un recuadro vacío y se
entrenaría con una etiqueta que no se ve.

Con LIBRARIUS_ALFABETO=ee1 el campo `ext` incluye también las letras nuevas y el cirílico (la copia de E4 queda en indice-e4.json).
Escribe <tipografias>/indice.json: [{archivo, familia, categoria, licencia, estilo}].
Uso: py tipografias.py
"""
import os
import json
import re
import sys
from collections import Counter
from pathlib import Path

from fontTools.ttLib import TTFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alfabeto  # noqa: E402

RAIZ = Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/tipografias')
# Signos que toda tipografía usada tiene que poder dibujar (los de los 6 idiomas; el resto del alfabeto es opcional).
OBLIGATORIOS = set(
    alfabeto.ASCII[1:] + 'áéíóúüñÁÉÍÓÚÜÑ¿¡àèìòùÀÈÌÒÙâêîôûãõçÇäëïöÄËÏÖß«»“”‘’–—…')
CATEGORIAS_OK = {'SERIF', 'SANS_SERIF', 'MONOSPACE', 'DISPLAY', 'HANDWRITING'}


def metadatos(carpeta):
    ruta = carpeta / 'METADATA.pb'
    texto = ruta.read_text(encoding='utf-8', errors='replace') if ruta.exists() else ''
    categoria = re.search(r'category:\s*"([A-Z_]+)"', texto)
    licencia = re.search(r'license:\s*"([A-Za-z0-9_.-]+)"', texto)
    nombre = re.search(r'name:\s*"([^"]+)"', texto)
    return (categoria.group(1) if categoria else '?', licencia.group(1) if licencia else '?',
            nombre.group(1) if nombre else carpeta.name)


# Signos que no todas las fuentes traen: la UNIÓN de todos los alfabetos latinos y cirílicos (E4, EE1, cirílico y E7), así el índice sirve
# para cualquier modelo y regenerarlo no le quita a uno lo que necesita otro (EO1 usa su propio indice-cjk).
_TODOS = alfabeto.ALFABETO_E4 + alfabeto.LATIN_EE1 + alfabeto.CIRILICO + alfabeto.SIGNOS_E7 + alfabeto.SIGNOS_V6 + alfabeto.ALFABETO
EXTRAS = [c for c in dict.fromkeys(_TODOS) if c not in OBLIGATORIOS]


def cubre(ruta):
    """(True, signos extra que trae la fuente) o (False, '') si le falta alguno de los obligatorios."""
    try:
        fuente = TTFont(str(ruta), lazy=True, fontNumber=0)
        cmap = fuente.getBestCmap() or {}
        faltan = [c for c in OBLIGATORIOS if ord(c) not in cmap]
        extras = ''.join(c for c in EXTRAS if ord(c) in cmap)
        fuente.close()
        return (not faltan), (extras if not faltan else '')
    except Exception:
        return False, ''


def main():
    indice, descartadas = [], Counter()
    for licencia_dir in ('ofl', 'apache'):
        for carpeta in sorted((RAIZ / 'google-fonts' / licencia_dir).iterdir()):
            if not carpeta.is_dir():
                continue
            categoria, licencia, familia = metadatos(carpeta)
            if categoria not in CATEGORIAS_OK:
                descartadas['categoría'] += 1
                continue
            for ttf in sorted(carpeta.glob('*.ttf')):
                ok, extras = cubre(ttf)
                if not ok:
                    descartadas['faltan signos'] += 1
                    continue
                estilo = 'italic' if 'italic' in ttf.name.lower() else 'normal'
                indice.append({'archivo': str(ttf.relative_to(RAIZ)).replace('\\', '/'), 'familia': familia,
                               'categoria': categoria, 'licencia': licencia, 'estilo': estilo, 'ext': extras,
                               'variable': '[' in ttf.name})
    salida = RAIZ / 'indice.json'
    salida.write_text(json.dumps(indice, ensure_ascii=False, indent=0), encoding='utf-8')
    print(f'{len(indice)} archivos de {len({i["familia"] for i in indice})} familias; descartados: {dict(descartadas)}')
    print('Por categoría:', dict(Counter(i['categoria'] for i in indice)))
    print('Por licencia:', dict(Counter(i['licencia'] for i in indice)))
    for nombre, grupo in (('griego', alfabeto.GRIEGO), ('matemáticas', alfabeto.MATEMATICAS[:30]), ('latín extendido', alfabeto.LATIN_EXTENDIDO), ('latín de EE1', alfabeto.LATIN_EE1), ('cirílico ruso', alfabeto.CIRILICO[:66]), ('cirílico completo', alfabeto.CIRILICO)):
        print(f'Fuentes con todo el {nombre}:', sum(all(c in i['ext'] for c in grupo) for i in indice))


if __name__ == '__main__':
    main()
