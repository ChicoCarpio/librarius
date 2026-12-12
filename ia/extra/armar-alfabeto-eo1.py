"""Arma el alfabeto de EO1 (chino simplificado, japonés y coreano) a partir de la frecuencia de los caracteres en los textos de Wikipedia ya descargados
(<LIBRARIUS_DATOS>\\textos\\wikipedia\\{zh,ja,ko}\\lote-*.txt) y lo guarda en ia/alfabeto_eo1.txt (una sola línea, UTF-8).
Se AGREGA a ALFABETO_E4 (los números de E4 no cambian); lo que E4 ya tiene no se repite.

Reglas:
- Chino simplificado: los caracteres más frecuentes del chino que existen en GB 2312 (la Wikipedia china mezcla simplificado y tradicional; el tradicional queda fuera
  del alfabeto y sus líneas se descartan solas al preparar las líneas).
- Japonés: hiragana y katakana completos más los kanji más frecuentes que existen en JIS X 0208.
- Coreano: las 2.350 sílabas más frecuentes (el tamaño de KS X 1001).
- Signos de puntuación de ancho completo de uso común y las cifras de ancho completo.

Uso: py extra/armar-alfabeto-eo1.py [--zh 3600] [--ja 2200]
"""
import argparse
import collections
import glob
import sys
from pathlib import Path

IA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IA))
import alfabeto  # noqa: E402  (el de E4: MODO por defecto)

TEXTOS = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/textos/wikipedia')
SALIDA = IA / 'alfabeto_eo1.txt'
PUNTUACION = '、。〃々〆〇「」『』（）〔〕［］【】《》〈〉！？：；，．／～〜・ー…‥―＆％＋＝＜＞' + '０１２３４５６７８９'
HIRAGANA = ''.join(chr(c) for c in range(0x3041, 0x3097))
KATAKANA = ''.join(chr(c) for c in range(0x30A1, 0x30FB)) + 'ー'


def codifica(c, codec):
    try:
        c.encode(codec)
        return True
    except UnicodeEncodeError:
        return False


def frecuencias(idioma):
    cuenta = collections.Counter()
    for f in sorted(glob.glob(str(TEXTOS / idioma / 'lote-*.txt'))):
        cuenta.update(open(f, encoding='utf-8', errors='ignore').read())
    return cuenta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--zh', type=int, default=3600)
    p.add_argument('--ja', type=int, default=2200)
    p.add_argument('--ko', type=int, default=2350)
    a = p.parse_args()
    ya = set(alfabeto.ALFABETO_E4)
    zh = [c for c, _ in frecuencias('zh').most_common() if 0x4E00 <= ord(c) <= 0x9FFF and codifica(c, 'gb2312')][:a.zh]
    ja = [c for c, _ in frecuencias('ja').most_common() if 0x4E00 <= ord(c) <= 0x9FFF and codifica(c, 'shift_jis')][:a.ja]
    ko = [c for c, _ in frecuencias('ko').most_common() if 0xAC00 <= ord(c) <= 0xD7A3][:a.ko]
    salida, vistos = [], set(ya)
    for grupo in (HIRAGANA, KATAKANA, PUNTUACION, ''.join(zh), ''.join(ja), ''.join(ko)):
        for c in grupo:
            if c not in vistos:
                vistos.add(c)
                salida.append(c)
    SALIDA.write_text(''.join(salida), encoding='utf-8')
    print(f'zh {len(zh)} + ja {len(ja)} (los que no estaban ya) + ko {len(ko)} + kana + signos -> {len(salida)} signos nuevos; {len(ya) + len(salida)} con los de E4 ({len(ya) + len(salida) + 1} clases)')


if __name__ == '__main__':
    main()
