"""Arma el alfabeto de EO5 (chino simplificado, japonés y coreano) contando la frecuencia de los caracteres en los textos con licencia aceptable
(MOT de Voice of America para zh y ko, Aozora Bunko para ja; los de los manifiestos que acepta licencias.aceptable_texto) y lo guarda en
ia/alfabeto_eo5.txt (una sola línea, UTF-8). Se AGREGA a ALFABETO_E4; lo que E4 ya tiene no se repite.

Reglas: chino = los hanzi más frecuentes que existen en GB 2312; japonés = kana completos + los kanji más frecuentes de JIS X 0208;
coreano = las 2.350 sílabas más frecuentes (KS X 1001); signos de ancho completo y cifras de ancho completo.

Uso: py extra/armar-alfabeto-eo5.py [--zh 3600] [--ja 2200] [--ko 2350]
"""
import os
import argparse
import collections
import json
import sys
from pathlib import Path

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402  (el de E4: MODO por defecto)
from licencias import aceptable_texto  # noqa: E402

DESTINO = Path(os.environ.get('LIBRARIUS_DATOS', 'datos'))
SALIDA = IA / 'alfabeto_eo5.txt'
PUNTUACION = '、。〃々〆〇「」『』（）〔〕［］【】《》〈〉！？：；，．／～〜・ー…‥―＆％＋＝＜＞' + '０１２３４５６７８９'
HIRAGANA = ''.join(chr(c) for c in range(0x3041, 0x3097))
KATAKANA = ''.join(chr(c) for c in range(0x30A1, 0x30FB)) + 'ー'


def codifica(c, codec):
    try:
        c.encode(codec)
        return True
    except UnicodeEncodeError:
        return False


def frecuencias():
    por_idioma = {'zh': collections.Counter(), 'ja': collections.Counter(), 'ko': collections.Counter()}
    fuentes = collections.Counter()
    for manifiesto in sorted(DESTINO.glob('manifiesto*.jsonl')):
        if manifiesto.name.endswith('.bak'):
            continue
        for linea in open(manifiesto, encoding='utf-8'):
            r = json.loads(linea)
            if (r.get('idioma') in por_idioma and aceptable_texto(r) and r.get('estado') == 'ok' and r.get('ruta', '').endswith('.txt')
                    and r.get('particion') == 'entrenamiento'):
                por_idioma[r['idioma']].update((DESTINO / r['ruta']).read_text(encoding='utf-8', errors='ignore'))
                fuentes[f"{r['idioma']}: {r.get('fuente')}"] += 1
    return por_idioma, fuentes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--zh', type=int, default=3600)
    p.add_argument('--ja', type=int, default=2200)
    p.add_argument('--ko', type=int, default=2350)
    a = p.parse_args()
    cuentas, fuentes = frecuencias()
    print('fuentes contadas:', dict(fuentes))
    ya = set(alfabeto.ALFABETO_E4)
    zh = [c for c, _ in cuentas['zh'].most_common() if 0x4E00 <= ord(c) <= 0x9FFF and codifica(c, 'gb2312')][:a.zh]
    ja = [c for c, _ in cuentas['ja'].most_common() if 0x4E00 <= ord(c) <= 0x9FFF and codifica(c, 'shift_jis')][:a.ja]
    ko = [c for c, _ in cuentas['ko'].most_common() if 0xAC00 <= ord(c) <= 0xD7A3][:a.ko]
    print(f'disponibles: zh {len(zh)} de {a.zh}, ja {len(ja)} de {a.ja}, ko {len(ko)} de {a.ko}')
    salida, vistos = [], set(ya)
    for grupo in (HIRAGANA, KATAKANA, PUNTUACION, ''.join(zh), ''.join(ja), ''.join(ko)):
        for c in grupo:
            if c not in vistos:
                vistos.add(c)
                salida.append(c)
    SALIDA.write_text(''.join(salida), encoding='utf-8')
    print(f'{len(salida)} signos nuevos; {len(ya) + len(salida)} con los de E4 ({len(ya) + len(salida) + 1} clases con el blanco CTC) -> {SALIDA.name}')


if __name__ == '__main__':
    main()
