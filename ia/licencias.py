r"""Filtro de licencias de los datos de entrenamiento (criterios: criterios legales de los datos de entrenamiento del autor, sección 1).
Fuera, siempre: CC BY-SA y GFDL («compartir igual»), la marca de dominio público (PDM; es una etiqueta, no una licencia), lo que no traiga licencia y
las tesis de HAL que hoy están bajo «Autorisation HAL» (lista en el informe legal del 2026-12-10).
Uso: from licencias import aceptable; if aceptable(registro_del_manifiesto): ..."""
import json
from pathlib import Path

DATOS_LEGALES = Path(__import__('os').environ.get('LICENCIAS_HAL', 'hal-cambios-de-licencia.json'))
MARCAS_FUERA = ('by-sa', 'gfdl', '/pdm/', 'publicdomain/mark', 'non-commercial', '/by-nc', '/by-nd', 'hal-authorisation')


def _hal_cambiadas():
    if not DATOS_LEGALES.exists():
        return set()
    ids = set()
    for r in json.loads(DATOS_LEGALES.read_text(encoding='utf-8')):
        ids.add('hal:' + r['halId'])
        if r.get('fusionado_en'):
            ids.add('hal:' + r['fusionado_en'])
    return ids


HAL_FUERA = _hal_cambiadas()


def aceptable(registro):
    """True si el documento del manifiesto puede entrenar: licencia abierta sin «compartir igual» y sin cambio posterior en HAL."""
    lic = (registro.get('licencia') or '').lower()
    if not lic or any(m in lic for m in MARCAS_FUERA):
        return False
    return registro.get('id') not in HAL_FUERA


def aceptable_texto(registro):
    """Lo mismo para los manifiestos de TEXTO (preparar-lineas.py). Wikipedia y Wikisource: fuera (BY-SA/GFDL).
    Gutenberg: solo con autor fallecido hasta 1955 (revisión legal del 2026-12-10). El resto: la licencia declarada, igual que aceptable()."""
    fuente = (registro.get('fuente') or '').lower()
    if fuente in ('wikipedia', 'wikisource'):
        return False
    if fuente == 'project gutenberg':
        try:
            return int(registro.get('anio_muerte_max')) <= 1955
        except (TypeError, ValueError):
            return False
    return aceptable(registro)
