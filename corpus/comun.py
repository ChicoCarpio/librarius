"""Piezas compartidas por los descargadores del corpus de Librarius.

- Rutas: los libros viven FUERA de Investigaciones (<LIBRARIUS_DATOS>), porque Investigaciones se respalda
  entera y los libros no van ni a git ni al respaldo (regla del plan, 2026-11-12).
- Manifiesto: un JSON por línea (manifiesto.jsonl) con la fuente, la URL, el autor, la base legal y la partición.
- Partición por OBRA (autor + título normalizados), no por archivo: dos ediciones del mismo libro caen siempre en la
  misma partición, así el banco nunca ve texto que se usó para entrenar.
"""
import hashlib
from collections import Counter
import json
import os
import re
import ssl
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DESTINO_POR_DEFECTO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))  # elegida por el usuario, 2026-11-12
IDIOMAS = ('es', 'en', 'fr', 'de', 'it', 'pt')

# Agente genérico: sin datos del usuario (regla de privacidad).
# Lista de certificados raíz de certifi (con la verificación ACTIVADA). El almacén de Windows no trae algunas autoridades
# hasta que un navegador las descarga y Python falla con «self-signed certificate in certificate chain» (visto en hal.science).
try:
    import certifi
    CONTEXTO_SSL = ssl.create_default_context(cafile=certifi.where())
except Exception:
    CONTEXTO_SSL = None

AGENTE = 'Librarius-corpus/0.1 (training data for in-house OCR models; polite bulk download)'

# Porcentajes de cada partición (por obra).
PORCENTAJE_BANCO = 5
PORCENTAJE_VALIDACION = 5

# Costa Rica, Ley 6683, art. 58: vida del autor + 70 años. Muerto en 1955 o antes => libre desde el 1-1-2026.
ANIO_ACTUAL = time.localtime().tm_year
ULTIMO_ANIO_MUERTE_LIBRE = ANIO_ACTUAL - 71


def normalizar(texto):
    texto = unicodedata.normalize('NFKD', texto or '')
    texto = ''.join(c for c in texto if not unicodedata.combining(c)).lower()
    return re.sub(r'[^a-z0-9]+', ' ', texto).strip()


def particion(clave_obra):
    """'banco' | 'validacion' | 'entrenamiento', estable para siempre según la obra."""
    n = int(hashlib.sha256(normalizar(clave_obra).encode()).hexdigest()[:8], 16) % 100
    if n < PORCENTAJE_BANCO:
        return 'banco'
    if n < PORCENTAJE_BANCO + PORCENTAJE_VALIDACION:
        return 'validacion'
    return 'entrenamiento'


PALABRAS = {  # las más comunes de cada idioma, para comprobar que el libro está en el idioma que dice el catálogo
    'es': 'de la que el en y los las del se por un con para una su al es lo como más pero sus le ya o este sí',
    'it': 'di e il la che in un è per una del le non si con da al dei sono come più alla della ma gli nel',
    'pt': 'de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele',
    'en': 'the of and to in a is that for it as was with be by on not he this are or his from at which',
    'fr': 'de la le et les des en un du une que est pour qui dans a par plus pas au sur ne se ce il',
    'de': 'der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an',
}


def idioma_real(texto):
    palabras = re.findall(r'[a-zà-ÿ]+', texto.lower())
    if len(palabras) < 50:
        return None
    cuenta = Counter(palabras)
    puntos = {i: sum(cuenta[w] for w in lista.split()) for i, lista in PALABRAS.items()}
    mejor = max(puntos, key=puntos.get)
    return mejor if puntos[mejor] > 0.12 * len(palabras) else None


class Manifiesto:
    """Un archivo por descargador (manifiesto.jsonl es el de Gutenberg; los demás, manifiesto-<fuente>.jsonl), para que
    dos descargas a la vez no escriban en el mismo archivo. Quien lea el corpus junta todos con leer_todo()."""

    def __init__(self, destino, nombre='manifiesto.jsonl'):
        self.ruta = Path(destino) / nombre
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ids = set()
        if self.ruta.exists():
            with open(self.ruta, encoding='utf-8') as f:
                for linea in f:
                    if linea.strip():
                        self.ids.add(json.loads(linea)['id'])

    def tiene(self, id_):
        return id_ in self.ids

    def agregar(self, registro):
        with open(self.ruta, 'a', encoding='utf-8') as f:
            f.write(json.dumps(registro, ensure_ascii=False) + '\n')
        self.ids.add(registro['id'])


def leer_todo(destino, solo_ok=True):
    """Todos los registros de todos los manifiestos del corpus."""
    registros = []
    for ruta in sorted(Path(destino).glob('manifiesto*.jsonl')):
        with open(ruta, encoding='utf-8') as f:
            registros += [json.loads(l) for l in f if l.strip()]
    return [r for r in registros if r.get('estado') == 'ok'] if solo_ok else registros


def descargar(url, intentos=6, espera_error=30, timeout=60):
    """Bytes de la URL, o None si da 404. Reintenta los demás errores con pausas crecientes (30, 60, 90… s): un
    servidor que responde 406, 429 o 5xx un rato (visto en Gutenberg el 2026-11-12) casi siempre vuelve solo."""
    url = urllib.parse.quote(url, safe=":/?&=%#+@,;")  # títulos con tildes en la dirección
    for intento in range(intentos):
        try:
            pedido = urllib.request.Request(url, headers={'User-Agent': AGENTE})
            with urllib.request.urlopen(pedido, timeout=timeout, context=CONTEXTO_SSL) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (400, 403, 406) or intento == intentos - 1:  # rechazo fijo: reintentar no sirve
                raise
            motivo = f'HTTP {e.code}'
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if intento == intentos - 1:
                raise
            motivo = type(e).__name__
        print(f'  Reintento {intento + 1}/{intentos - 1} en {espera_error * (intento + 1)} s por {motivo}: {url}',
              flush=True)
        time.sleep(espera_error * (intento + 1))


def guardar_texto(ruta, texto):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(ruta.suffix + '.tmp')
    temporal.write_text(texto, encoding='utf-8', newline='\n')
    os.replace(temporal, ruta)
    return hashlib.sha256(texto.encode('utf-8')).hexdigest()
