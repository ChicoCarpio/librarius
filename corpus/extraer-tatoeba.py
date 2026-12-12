r"""Tatoeba, solo frases CC0 (revisión legal 2026-12-10: primero el subconjunto CC0, que no pide atribución por frase). Hoy sirve para el bielorruso (be).
Bajar: https://downloads.tatoeba.org/exports/sentences_CC0.tar.bz2 a <LIBRARIUS_DATOS>\tatoeba y descomprimir.
Uso: py extraer-tatoeba.py"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import Manifiesto, particion  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
IDIOMAS = {'bel': 'be'}


def main():
    man = Manifiesto(DESTINO, 'manifiesto-tatoeba.jsonl')
    por = {}
    for l in open(DESTINO / 'tatoeba' / 'sentences_CC0.csv', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 3 and p[1] in IDIOMAS and len(p[2]) >= 6:
            por.setdefault((IDIOMAS[p[1]], particion('tatoeba:' + p[0])), []).append(p[2])
    for (lang, part), frases in sorted(por.items()):
        ruta = DESTINO / 'tatoeba' / 'textos' / lang / f'tatoeba-cc0-{part}.txt'
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text('\n'.join(frases) + '\n', encoding='utf-8', newline='\n')
        id_ = f'tatoeba-cc0:{lang}:{part}'
        if not man.tiene(id_):
            man.agregar({'id': id_, 'fuente': 'Tatoeba (CC0)', 'url': 'https://downloads.tatoeba.org/exports/sentences_CC0.tar.bz2', 'idioma': lang,
                         'titulo': f'Tatoeba CC0 {lang} ({part})', 'autores': 'colaboradores de Tatoeba', 'licencia': 'https://creativecommons.org/publicdomain/zero/1.0/',
                         'estado': 'ok', 'ruta': ruta.relative_to(DESTINO).as_posix(), 'caracteres': sum(map(len, frases)), 'dominio_publico_cr': 'no',
                         'base_legal': 'Tatoeba frases CC0; revisión legal 2026-12-10', 'particion': part, 'fecha': time.strftime('%Y-%m-%d')})
        print(lang, part, len(frases), flush=True)


if __name__ == '__main__':
    main()
