"""Líneas REALES de letra gótica (Fraktur) y latín antiguo de GT4HistOCR (CC BY 4.0) en el formato del pozo de PDF (pool_pdf.py).

Lee <destino>/gt4histocr/GT4HistOCR.tar en continuo (el tar trae tars .bz2 dentro) y escribe en <destino>/lineas-gotico/<particion>/
imagenes.bin, indice.npy, textos.txt, igual que preparar-lineas-pdf.py. La partición se decide por LIBRO con la misma regla estable del proyecto
(banco 5 %, validación 5 %, entrenamiento 90 %): los libros del banco nunca se entrenan.

Transcripciones diplomáticas -> convención de Librarius y de las transcripciones de Wikisource: ſ -> s, ꝛ -> r, e volada sobre a/o/u -> ä ö ü, etc.
Una línea con algo que el alfabeto no tenga se descarta entera (se cuentan los signos para ampliar la tabla si hace falta).
Los autores advierten que cada subcorpus transcribe con reglas distintas; por eso se limita cuánto aporta cada libro y se mezcla con poco peso.
Atribución obligada (CC BY 4.0): Springmann, Reul, Dipper y Baiter (2018), «Ground Truth for training OCR engines on historical documents in German
Fraktur and Early Modern Latin», JLCL 33(1).
Uso: py preparar-lineas-gotico.py [--por-libro 2500] [--limite N] [--sondeo]
"""
import argparse
import sys
import tarfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / 'corpus'))
import alfabeto  # noqa: E402
from comun import particion  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
ALTO_MAX = 64
IDIOMAS = ('es', 'en', 'fr', 'de', 'it', 'pt')

COMPUESTOS = {'a\u0364': 'ä', 'o\u0364': 'ö', 'u\u0364': 'ü', 'A\u0364': 'Ä', 'O\u0364': 'Ö', 'U\u0364': 'Ü',
              'e\u0364': 'e', 'ů': 'u', 'Ů': 'U'}
SIMPLES = str.maketrans({'ſ': 's', 'ꝛ': 'r', 'ʒ': 'z', 'Ʒ': 'Z', '⸗': '-', '⹀': '=', '—': '—', '‒': '–', '‑': '-',
                         'ꝰ': 'us', 'ꝯ': 'con', '℞': 'R', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
                         '\u0303': '', '\u0304': '', '\u0306': '', '\u0307': '', '\u0308': '\u0308', '\u030a': '', '\u0364': ''})


def normalizar(texto):
    for a, b in COMPUESTOS.items():
        texto = texto.replace(a, b)
    texto = unicodedata.normalize('NFC', texto).translate(SIMPLES)
    return unicodedata.normalize('NFC', texto)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=DESTINO)
    p.add_argument('--por-libro', type=int, default=2500)
    p.add_argument('--limite', type=int, default=0, help='parar tras N líneas leídas (para probar)')
    p.add_argument('--sondeo', action='store_true', help='solo contar signos desconocidos, sin escribir')
    a = p.parse_args()
    tar_ruta = a.destino / 'gt4histocr' / 'GT4HistOCR.tar'
    salida = {}
    if not a.sondeo:
        for part in ('entrenamiento', 'validacion', 'banco'):
            carpeta = a.destino / 'lineas-gotico' / part
            carpeta.mkdir(parents=True, exist_ok=True)
            for f in carpeta.glob('*'):
                f.unlink()
            salida[part] = {'bin': open(carpeta / 'imagenes.bin', 'wb'), 'txt': open(carpeta / 'textos.txt', 'w', encoding='utf-8', newline='\n'),
                            'indice': [], 'offset': 0, 'carpeta': carpeta}
    desconocidos, descartadas, escritas, leidas = Counter(), Counter(), Counter(), 0
    por_libro = Counter()
    t0 = time.time()
    with open(tar_ruta, 'rb') as f, tarfile.open(fileobj=f, mode='r|') as externo:
        for miembro in externo:
            if not miembro.name.endswith('.bz2'):
                continue
            corpus = Path(miembro.name).name.split('.')[0]
            pendientes = {}
            try:
                with tarfile.open(fileobj=externo.extractfile(miembro), mode='r|bz2') as interno:
                    for k in interno:
                        if not k.isfile() or not (k.name.endswith('.gt.txt') or k.name.endswith('.nrm.png') or k.name.endswith('.bin.png')):
                            continue
                        carpeta_libro, nombre = k.name.rsplit('/', 1)
                        clave = (carpeta_libro, nombre.split('.')[0])
                        es_txt = k.name.endswith('.txt')
                        if not es_txt and 'png' in pendientes.get(clave, {}) and not k.name.endswith('.nrm.png'):
                            continue                                # ya hay una imagen de esa línea: se prefiere la normalizada
                        datos = interno.extractfile(k).read()
                        sitio = pendientes.setdefault(clave, {})
                        sitio['txt' if es_txt else 'png'] = datos
                        if len(sitio) < 2:
                            continue
                        del pendientes[clave]
                        leidas += 1
                        libro = carpeta_libro
                        part = particion(libro)
                        if a.limite and leidas > a.limite:
                            raise StopIteration
                        if por_libro[libro] >= a.por_libro and part == 'entrenamiento':
                            continue
                        texto = normalizar(sitio['txt'].decode('utf-8').strip())
                        limpio = alfabeto.limpiar_linea(texto)
                        if limpio is None or len(limpio) < 5:
                            descartadas[corpus] += 1
                            for c in texto:
                                if c not in alfabeto.CARACTER_A_INDICE and c != ' ':
                                    desconocidos[c] += 1
                            continue
                        imagen = cv2.imdecode(np.frombuffer(sitio['png'], np.uint8), cv2.IMREAD_GRAYSCALE)
                        if imagen is None or imagen.shape[0] < 10 or imagen.shape[1] < 30:
                            continue
                        if imagen.shape[0] > ALTO_MAX:
                            imagen = cv2.resize(imagen, (max(8, round(imagen.shape[1] * ALTO_MAX / imagen.shape[0])), ALTO_MAX), interpolation=cv2.INTER_AREA)
                        por_libro[libro] += 1
                        escritas[(corpus, part)] += 1
                        if a.sondeo:
                            continue
                        s = salida[part]
                        s['bin'].write(imagen.tobytes())
                        s['txt'].write(limpio + '\n')
                        idioma = IDIOMAS.index('it') if corpus.lower().startswith('earlymodernlatin') else IDIOMAS.index('de')
                        s['indice'].append((s['offset'], imagen.shape[0], imagen.shape[1], len(limpio), idioma))
                        s['offset'] += imagen.shape[0] * imagen.shape[1]
                        if sum(escritas.values()) % 20000 == 0:
                            print(f'  {sum(escritas.values())} líneas, {leidas} leídas, {time.time() - t0:.0f} s', flush=True)
            except StopIteration:
                pass
            except (tarfile.ReadError, EOFError, OSError) as e:
                print(f'  {corpus}: el archivo termina antes de tiempo ({type(e).__name__})', flush=True)
            print(f'{corpus}: listo ({sum(v for (c, _), v in escritas.items() if c == corpus)} líneas guardadas, {descartadas[corpus]} descartadas, sin pareja {len(pendientes)})', flush=True)
            if a.limite and leidas > a.limite:
                break
    for s in salida.values():
        s['bin'].close()
        s['txt'].close()
        np.save(s['carpeta'] / 'indice.npy', np.array(s['indice'], np.int64).reshape(-1, 5))
    print('Guardadas por (corpus, partición):', dict(escritas))
    print('Signos desconocidos más comunes:', desconocidos.most_common(40))


if __name__ == '__main__':
    main()
