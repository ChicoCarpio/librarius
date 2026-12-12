"""Descarga GT4HistOCR (Springmann et al., 2018, Zenodo 1344132, CC BY 4.0): líneas impresas históricas en alemán gótico (Fraktur) y latín antiguo,
con imagen de la línea y transcripción diplomática. Sirve para que Librarius aprenda la letra gótica, que no tiene en ningún otro dato.

Se guarda en <destino>/gt4histocr/GT4HistOCR.tar (fuera del repositorio) y se reanuda si se corta.
Atribución obligada (CC BY 4.0): Springmann, Reul, Dipper, Baiter. «Ground Truth for training OCR engines on historical documents in German Fraktur
and Early Modern Latin». JLCL 33(1), 2018.
Uso: py descargar-gt4histocr.py
"""
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import AGENTE, CONTEXTO_SSL, DESTINO_POR_DEFECTO  # noqa: E402

URL = 'https://zenodo.org/api/records/1344132/files/GT4HistOCR.tar/content'
TAMANO = 4_030_000_000          # aproximado, solo para el avance


def main():
    carpeta = DESTINO_POR_DEFECTO / 'gt4histocr'
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / 'GT4HistOCR.tar'
    for intento in range(20):
        tengo = destino.stat().st_size if destino.exists() else 0
        peticion = urllib.request.Request(URL, headers={'User-Agent': AGENTE, **({'Range': f'bytes={tengo}-'} if tengo else {})})
        try:
            with urllib.request.urlopen(peticion, context=CONTEXTO_SSL, timeout=120) as r:
                if tengo and r.status != 206:
                    tengo = 0                                   # el servidor no reanuda: se empieza de nuevo
                total = tengo + int(r.headers.get('Content-Length', 0))
                t0, hecho = time.time(), tengo
                with open(destino, 'ab' if tengo else 'wb') as f:
                    while True:
                        trozo = r.read(1 << 20)
                        if not trozo:
                            break
                        f.write(trozo)
                        hecho += len(trozo)
                        if (hecho // (1 << 20)) % 200 == 0:
                            print(f'  {hecho / 1e9:.2f} / {total / 1e9:.2f} GB  {(hecho - tengo) / 1e6 / max(1, time.time() - t0):.1f} MB/s', flush=True)
            if destino.stat().st_size >= total > 0:
                print(f'Listo: {destino.stat().st_size / 1e9:.2f} GB', flush=True)
                return
        except Exception as e:
            print(f'  corte ({type(e).__name__}: {str(e)[:60]}), reintento {intento + 1}', flush=True)
            time.sleep(10)


if __name__ == '__main__':
    main()
