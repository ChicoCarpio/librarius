r"""Aozora Bunko (japonés): obras de dominio público para dibujar líneas de entrenamiento de Librarius O (japonés).
Criterio (revisión legal 2026-12-10 y decisión del titular): obra sin derechos en Aozora (作品著作権フラグ = なし) Y todas las personas listadas
(autores y traductores) fallecidas hasta 1955 (1956-1967 no). Se limpian las anotaciones de Aozora (ruby, notas ［＃…］, encabezado y pie).
Uso: py descargar-aozora.py [--max 1500]"""
import argparse, csv, io, json, random, re, sys, time, zipfile
from pathlib import Path
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import Manifiesto, particion  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
CARPETA = DESTINO / 'aozora'
AGENTE = 'MiniCookies-corpus/1.0 (investigacion de modelos propios)'
I_ID, I_TITULO, I_OBRA_FLAG, I_PERSONA, I_ROL, I_MUERTE, I_PERSONA_FLAG, I_URL_TXT = 0, 1, 10, 14, 23, 25, 26, 45


def candidatas():
    z = zipfile.ZipFile(CARPETA / 'lista.zip')
    filas = list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding='utf-8-sig')))[1:]
    obras = {}
    for f in filas:
        obras.setdefault(f[I_ID], []).append(f)
    buenas = []
    for id_, fs in obras.items():
        if fs[0][I_OBRA_FLAG] != '\u306a\u3057' or not fs[0][I_URL_TXT].endswith('.zip') or 'aozora.gr.jp' not in fs[0][I_URL_TXT]:
            continue
        muertes = []
        for f in fs:
            m = re.match(r'(\d{4})', f[I_MUERTE])
            muertes.append(int(m.group(1)) if m and f[I_PERSONA_FLAG] == '\u306a\u3057' else 9999)
        if max(muertes) <= 1955:
            buenas.append((id_, fs[0][I_TITULO], fs[0][I_URL_TXT], max(muertes)))
    return buenas


RUBY = re.compile('\u300a[^\u300b]*\u300b')          # 《よみ》
NOTA = re.compile('\uff3b\uff03[^\uff3d]*\uff3d')     # ［＃…］
def limpiar(t):
    t = t.replace('\r', '')
    partes = t.split('-------------------------------------------------------')
    if len(partes) >= 3:                              # encabezado explicativo entre dos rayas
        t = partes[2]
    t = t.split('\n\u5e95\u672c\uff1a')[0]            # pie «底本：»
    t = RUBY.sub('', t).replace('\uff5c', '')
    t = NOTA.sub('', t)
    return '\n'.join(l.strip() for l in t.split('\n') if l.strip())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max', type=int, default=1500); a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    buenas = candidatas()
    print(f'obras que cumplen el criterio: {len(buenas)}', flush=True)
    random.Random(20261210).shuffle(buenas)
    man = Manifiesto(DESTINO, 'manifiesto-aozora.jsonl')
    n = 0
    for id_, titulo, url, muerte in buenas:
        if n >= a.max:
            break
        mid = f'aozora:{id_}'
        if man.tiene(mid):
            n += 1; continue
        try:
            datos = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': AGENTE}), timeout=60).read()
            z = zipfile.ZipFile(io.BytesIO(datos))
            txt = z.read([x for x in z.namelist() if x.endswith('.txt')][0]).decode('shift_jis', errors='ignore')
        except Exception as e:
            print('fallo', id_, type(e).__name__, flush=True); continue
        texto = limpiar(txt)
        if len(texto) < 2000:
            continue
        ruta = CARPETA / 'textos' / 'ja' / f'{id_}.txt'
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(texto, encoding='utf-8', newline='\n')
        man.agregar({'id': mid, 'fuente': 'Aozora Bunko', 'url': url, 'idioma': 'ja', 'titulo': titulo, 'autores': f'fallecidos hasta {muerte}',
                     'licencia': 'https://www.aozora.gr.jp/guide/kijyunn.html', 'estado': 'ok', 'ruta': ruta.relative_to(DESTINO).as_posix(),
                     'caracteres': len(texto), 'dominio_publico_cr': 'si', 'base_legal': 'Aozora Bunko: obra sin derechos; personas fallecidas hasta 1955; revisión legal 2026-12-10',
                     'particion': particion(mid), 'fecha': time.strftime('%Y-%m-%d')})
        n += 1
        if n % 100 == 0:
            print(n, flush=True)
        time.sleep(0.7)
    print('listas', n, flush=True)


if __name__ == '__main__':
    main()
