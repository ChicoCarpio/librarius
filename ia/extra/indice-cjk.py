"""Índice de tipografías para EO1: qué fuentes de <LIBRARIUS_DATOS>\\tipografias\\google-fonts dibujan los caracteres del chino simplificado, del
japonés y del coreano (los de ia/alfabeto_eo1.txt). Escribe tipografias/indice-cjk.json con el mismo formato que indice.json más `idiomas`
(en cuáles cubre al menos el 85 % de los caracteres propios; cada línea se vuelve a comprobar signo por signo al dibujarla) y `ext` (los signos de EO1 que dibuja).

Uso (desde ia/):  LIBRARIUS_ALFABETO=eo2 py extra/indice-cjk.py   (eo2 desde 2026-12-07; copia del de EO1: tipografias/indice-cjk-antes-eo2.json)
"""
import glob
import json
import os
import sys
from pathlib import Path

from fontTools.ttLib import TTFont

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402

RAIZ = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/tipografias')
UMBRAL = 0.85


def codifica(c, codec):
    try:
        c.encode(codec)
        return True
    except UnicodeEncodeError:
        return False


def main():
    if alfabeto.FAMILIA != 'eo1':
        sys.exit('hay que correr con LIBRARIUS_ALFABETO=eo1 o eo2 (eo2 agrega al `ext` los signos de E7 que trae cada fuente)')
    nuevos = [c for c in alfabeto.ALFABETO if c not in set(alfabeto.ALFABETO_E4)]
    hanzi = [c for c in nuevos if 0x4E00 <= ord(c) <= 0x9FFF]
    conjuntos = {
        'zh': [c for c in hanzi if codifica(c, 'gb2312')],
        'ja': [c for c in nuevos if 0x3041 <= ord(c) <= 0x30FF] + [c for c in hanzi if codifica(c, 'shift_jis')],
        'ko': [c for c in nuevos if 0xAC00 <= ord(c) <= 0xD7A3],
    }
    print({k: len(v) for k, v in conjuntos.items()})
    previo = {e['archivo']: e for e in json.loads((RAIZ / 'indice.json').read_text(encoding='utf-8'))}
    salida = []
    for ruta in sorted(glob.glob(str(RAIZ / 'google-fonts' / '**' / '*.ttf'), recursive=True)):
        rel = os.path.relpath(ruta, RAIZ).replace(os.sep, '/')
        if '/ofl/' not in '/' + rel and '/apache/' not in '/' + rel:
            continue
        try:
            cm = TTFont(ruta, lazy=True).getBestCmap()
        except Exception:
            continue
        if not cm or len(cm) < 3000:
            continue
        idiomas = [i for i, cs in conjuntos.items() if sum(ord(c) in cm for c in cs) >= UMBRAL * len(cs)]
        if not idiomas:
            continue
        base = previo.get(rel, {})
        salida.append({'archivo': rel, 'familia': base.get('familia', Path(ruta).parent.name), 'categoria': base.get('categoria', 'SANS_SERIF'),
                       'licencia': base.get('licencia', 'OFL'), 'estilo': base.get('estilo', 'normal'), 'variable': base.get('variable', '[' in Path(ruta).name),
                       'idiomas': idiomas, 'ext': ''.join(c for c in alfabeto.ALFABETO if ord(c) in cm)})
    (RAIZ / 'indice-cjk.json').write_text(json.dumps(salida, ensure_ascii=False), encoding='utf-8')
    por_idioma = {i: sum(i in e['idiomas'] for e in salida) for i in conjuntos}
    print(f'{len(salida)} fuentes; por idioma: {por_idioma}')
    from collections import Counter
    print(Counter(e['categoria'] for e in salida))


if __name__ == '__main__':
    main()
