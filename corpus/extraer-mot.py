r"""MOT (Multilingual Open Text, noticias de Voice of America; CC BY 4.0, origen: obra del gobierno federal de EE. UU.): texto para Librarius C (ru, uk, sr, mk),
O (ko, zh) y turco. Condiciones de la revisión legal 2026-12-10: solo content_type «article» y se descarta todo artículo con AFP, AP, Reuters, dpa o EFE
(autor o firma en el texto): esos textos no son de dominio público.
Crédito: Palen-Michel, Kim y Lignos (2022), «Multilingual Open Text Release 1: Public Domain News in 44 Languages», LREC; https://github.com/bltlab/mot (CC BY 4.0).
Uso: py extraer-mot.py [--mb 60]   (lee <LIBRARIUS_DATOS>\mot\*.tgz y escribe textos/mot/<idioma>/ y manifiesto-mot.jsonl)"""
import argparse, json, re, sys, tarfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import Manifiesto, particion  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
IDIOMA = {'rus': 'ru', 'ukr': 'uk', 'srp': 'sr', 'mkd': 'mk', 'kor': 'ko', 'tur': 'tr', 'cmn': 'zh'}
AGENCIAS = re.compile(r'\b(AFP|AP|Reuters|dpa|DPA|EFE|Associated Press|Agence France|\u0420\u0435\u0439\u0442\u0435\u0440\u0441)\b|\u0440\u043e\u0439\u0442\u0435\u0440|\u0440\u0435\u0439\u0442\u0435\u0440|\u0422\u0410\u0421\u0421')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mb', type=int, default=60, help='tope de MB de texto por idioma y sitio'); a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    man = Manifiesto(DESTINO, 'manifiesto-mot.jsonl')
    for tgz in sorted((DESTINO / 'mot').glob('*.tgz')):
        sitio = tgz.stem
        lang = IDIOMA[sitio[:3]]
        salida = {'entrenamiento': [], 'validacion': [], 'banco': []}
        bytes_, n, omit = 0, 0, 0
        with tarfile.open(tgz, 'r|gz') as t:
            for m in t:
                if not m.isfile() or '/article/' not in m.name or not m.name.endswith('.json'):
                    continue
                d = json.loads(t.extractfile(m).read().decode('utf-8'))
                if d.get('content_type') != 'article':
                    continue
                texto = '\n'.join(p.strip() for p in d.get('paragraphs', []) if p.strip())
                if len(texto) < 400 or AGENCIAS.search(' '.join(d.get('authors') or [])) or AGENCIAS.search(texto):
                    omit += 1
                    continue
                salida[particion(d['filename'])].append(texto)
                bytes_ += len(texto.encode('utf-8')); n += 1
                if bytes_ > a.mb * 1_000_000:
                    break
        for p, textos in salida.items():
            if not textos:
                continue
            ruta = DESTINO / 'mot' / 'textos' / lang / f'{sitio}-{p}.txt'
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text('\n'.join(textos) + '\n', encoding='utf-8', newline='\n')
            id_ = f'mot:{sitio}:{p}'
            if not man.tiene(id_):
                man.agregar({'id': id_, 'fuente': 'MOT (Voice of America)', 'url': f'https://github.com/bltlab/mot/releases/tag/v1.11 ({tgz.name})', 'idioma': lang,
                             'titulo': f'MOT {sitio} ({p})', 'autores': 'Voice of America', 'licencia': 'https://creativecommons.org/licenses/by/4.0/', 'estado': 'ok',
                             'ruta': ruta.relative_to(DESTINO).as_posix(), 'caracteres': sum(map(len, textos)), 'dominio_publico_cr': 'no',
                             'base_legal': 'MOT CC BY 4.0; artículos de VOA sin agencias; revisión legal 2026-12-10', 'particion': p, 'fecha': time.strftime('%Y-%m-%d')})
        print(f'{sitio}: {n} artículos ({bytes_ / 1e6:.0f} MB), {omit} omitidos por agencia o cortos', flush=True)


if __name__ == '__main__':
    main()
