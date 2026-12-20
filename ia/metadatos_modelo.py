"""Datos de autor que el entrenamiento guarda dentro de cada punto de control (clave `meta`).

Versión pública reducida: en el desarrollo, este módulo también guarda la descripción de los datos de cada versión y firma los ONNX
publicados (mismo formato para toda la familia de modelos de Mini Cookies).
"""
import datetime

AUTOR = 'Daniels Torres Solano (Mini Cookies)'
COPYRIGHT = '© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados. All rights reserved.'
LICENCIA = ('Licencia de Código Fuente y Modelos de Mini Cookies, versión 1.3: https://www.minicookies.net/terminos#modelos-ia. Este modelo solo se puede usar '
            'dentro de las herramientas de minicookies.net.')
SITIO = 'https://www.minicookies.net'
REPOSITORIO = 'https://github.com/ChicoCarpio/MiniCookies-Home'


def meta(familia, experimento, alto=None, con_alfabeto=True, clases=None):
    """Diccionario de texto con los datos del autor y del entrenamiento. familia: 'librarius' o 'versus'."""
    d = {'nombre': f'{familia.capitalize()} ({experimento})', 'autor': AUTOR, 'copyright': COPYRIGHT, 'licencia': LICENCIA, 'sitio': SITIO,
         'repositorio': REPOSITORIO, 'experimento': experimento, 'fecha': datetime.date.today().isoformat()}
    if familia == 'librarius':
        import alfabeto
        clases = clases or alfabeto.N_CLASES
        d.update({'alto_entrada': str(alto or 32), 'paso_ctc': '4', 'clases': str(clases)})
        if con_alfabeto:
            d['alfabeto'] = alfabeto.ALFABETO[:clases - 1]
    else:
        d.update({'multiplo_de_entrada': '32', 'umbral_logit': '0'})
    return d
