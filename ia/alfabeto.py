"""Alfabeto de Librarius (6 idiomas latinos: es, en, fr, de, it, pt) y limpieza de texto para el corpus.

El modelo no ve nada fuera de este alfabeto: una línea con un carácter de afuera se descarta al preparar los datos (no se
«inventa» una sustitución que enseñaría una lectura falsa). Índice 0 de la red = espacio en blanco de CTC («blank»).
"""
import os
import re
import unicodedata
from pathlib import Path

ASCII = ''.join(chr(c) for c in range(32, 127))                      # 95 signos, incluye el espacio
LATIN = 'áéíóúüñÁÉÍÓÚÜÑ¿¡àèìòùÀÈÌÒÙâêîôûÂÊÎÔÛãõÃÕçÇäëïöÄËÏÖßœŒæÆÿ'
SIGNOS = '«»“”‘’„–—…·°§€£ªº½¼¾×±'
# --- Ampliación de E2 (2026-11-13). Se AGREGAN al final para que los números de las 173 letras de E1 no cambien.
GRIEGO = 'ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρςστυφχψω'
MATEMATICAS = '≤≥≠≈≡∞∑∏∫√∂∇∈∉⊂⊃⊆⊇∪∩∀∃∧∨¬→←↔⇒⇔∝∼≪≫⊥∥∠∘⋅∓′″‰¹⁰³⁴ⁿ₀₁₂₃µℓℝℕℤℚℂ•†‡¶©®™²'
LATIN_EXTENDIDO = 'ăąćčďđēěęğīıłńňōőřśšşťūůűźżžșț' + 'ĂĄĆČĎĐĒĚĘĞĪİŁŃŇŌŐŘŚŠŞŤŪŮŰŹŻŽȘȚ' + 'ſ'
ALFABETO_E1 = ASCII + LATIN + SIGNOS
ALFABETO_E4 = ALFABETO_E1 + GRIEGO + MATEMATICAS + LATIN_EXTENDIDO       # E2, E3 y E4 (350 signos): Librarius Phone V1

# --- Ampliación de EE1 (2026-11-13): más idiomas europeos y el cirílico. También se AGREGA al final (los números de E4 no cambian).
#   nórdicos å ø þ ð, catalán ŀ, lituano y letón ė ų į ā ģ ķ ļ ņ, maltés ħ ċ ġ, galés ŵ ŷ, rumano con cedilla ţ.
LATIN_EE1 = 'åøþðŀėųįāģķļņħċġŵŷţ' + 'ÅØÞÐĿĖŲĮĀĢĶĻŅĦĊĠŴŶŢ'
#   ruso, ucraniano, bielorruso, búlgaro, serbio y macedonio, más las letras de la ortografía rusa anterior a 1918 (ѣ ѳ ѵ).
CIRILICO = ('АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ' + 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
            + 'ҐЄІЇЎЂЈЉЊЋЏЃЅЌ' + 'ґєіїўђјљњћџѓѕќ' + 'ѢѲѴ' + 'ѣѳѵ')
ALFABETO_DEE = ALFABETO_E4 + LATIN_EE1 + CIRILICO          # EE1 y EE2 originales (europeos + cirílico juntos): DESCARTADOS, quedan como DEE1 y DEE2
ALFABETO_EC1 = ALFABETO_E4 + CIRILICO                      # EC1: solo cirílico (más el latín de E4 para las palabras sueltas en otro alfabeto)
ALFABETO_EE1 = ALFABETO_E4 + LATIN_EE1                     # EE1 nuevo: solo europeos latinos
# EO1 (2026-11-14): chino simplificado, japonés y coreano. Los caracteres salen de ia/alfabeto_eo1.txt (extra/armar-alfabeto-eo1.py); se agregan a E4.
_ARCHIVO_EO1 = Path(__file__).resolve().parent / 'alfabeto_eo1.txt'
ALFABETO_EO1 = ALFABETO_E4 + (_ARCHIVO_EO1.read_text(encoding='utf-8').strip(chr(10)) if _ARCHIVO_EO1.exists() else '')
# E7 (2026-11-15, futuro Librarius Phone V3): monedas, casillas y viñetas de formularios, abreviaturas, fracciones, superíndices y
# flechas que faltaban (pedido del usuario: el ₡ de una factura y muchos signos más). Se AGREGAN al final de E4: sus números no cambian.
# Sin signos que se confundan con otros ya existentes (∆ con Δ, ◦ con °, ✔ con ✓, ✘ con ✗, ▪ con ■).
SIGNOS_E7 = '₡¥¢₩₹₽₱₿№℅÷⅓⅔⅛⁵⁶⁷⁸⁹↑↓⇐‹›‚☐☑☒✓✗●○■□◆◇★☆'
ALFABETO_E7 = ALFABETO_E4 + SIGNOS_E7
IDIOMAS_ORIENTALES = ('zh', 'ja', 'ko')
IDIOMAS_E4 = ('es', 'en', 'fr', 'de', 'it', 'pt')
IDIOMAS_CIRILICOS = ('ru', 'uk', 'bg', 'sr', 'be', 'mk')
IDIOMAS_LATINOS_EE1 = ('nl', 'sv', 'da', 'no', 'fi', 'pl', 'cs', 'sk', 'hu', 'ro', 'tr', 'ca', 'hr', 'sl', 'lt', 'lv', 'et')
IDIOMAS_NUEVOS_EE1 = IDIOMAS_LATINOS_EE1 + IDIOMAS_CIRILICOS          # los 23 de los DEE
# Decisión del usuario (2026-11-14): se separan los modelos. E4 = derivados del latín (6), EC1 = cirílicos, EE1 = europeos latinos, EO1 = orientales (más adelante).
# El alfabeto en uso lo dice LIBRARIUS_ALFABETO: e4 (por defecto, Librarius Phone V1), ec1, ee1 o dee (para leer los descartados DEE1/DEE2).
MODO = os.environ.get('LIBRARIUS_ALFABETO', 'e4').lower()
assert MODO in ('e4', 'e7', 'ec1', 'ee1', 'dee', 'eo1', 'ee2', 'ec2', 'eo2'), f'LIBRARIUS_ALFABETO desconocido: {MODO}'
# Segunda generación (2026-12-07): EE2, EC2 y EO2 = EE1, EC1 y EO1 + los signos de E7 (Phone V3) AGREGADOS al final (los números de la primera
# generación no cambian: se entrena desde sus pesos). FAMILIA dice a qué familia pertenece el modo (pesos por idioma, fuentes, validación).
FAMILIA = {'ee2': 'ee1', 'ec2': 'ec1', 'eo2': 'eo1'}.get(MODO, MODO)
CON_SIGNOS_E7 = MODO in ('e7', 'ee2', 'ec2', 'eo2')
EN_EE1 = MODO not in ('e4', 'e7')          # «alfabeto ampliado» (nombre histórico: lo usan el generador y las herramientas)
ALFABETO = {'e4': ALFABETO_E4, 'e7': ALFABETO_E7, 'ec1': ALFABETO_EC1, 'ee1': ALFABETO_EE1, 'dee': ALFABETO_DEE, 'eo1': ALFABETO_EO1,
            'ee2': ALFABETO_EE1 + SIGNOS_E7, 'ec2': ALFABETO_EC1 + SIGNOS_E7, 'eo2': ALFABETO_EO1 + SIGNOS_E7}[MODO]
# Los idiomas con pozo de texto y con peso en el generador. EC1 suma en, de y fr con poco peso para no olvidar las palabras en latino dentro de un texto cirílico.
IDIOMAS = {'e4': IDIOMAS_E4, 'e7': IDIOMAS_E4, 'ec1': IDIOMAS_CIRILICOS + ('en', 'de', 'fr'), 'ee1': IDIOMAS_LATINOS_EE1, 'dee': IDIOMAS_NUEVOS_EE1, 'eo1': IDIOMAS_ORIENTALES}[FAMILIA]
CARACTER_A_INDICE = {c: i + 1 for i, c in enumerate(ALFABETO)}      # 0 queda para el blank de CTC
INDICE_A_CARACTER = {i: c for c, i in CARACTER_A_INDICE.items()}
N_CLASES = len(ALFABETO) + 1

_SUSTITUCIONES = str.maketrans({
    ' ': ' ', '\t': ' ', ' ': ' ', ' ': ' ', ' ': ' ', ' ': ' ',
    '‐': '-', '‑': '-', '−': '-', '‒': '–', '―': '—',
    '`': "'", '´': "'", 'ʼ': '’',                              # las primas ′ ″ ahora son signos propios
    '­': '', '​': '', '﻿': '', '_': '',            # '_' = marca de cursiva de Gutenberg
})
_ESPACIOS = re.compile(r' {2,}')


def limpiar_linea(texto):
    """Línea limpia, o None si trae algo fuera del alfabeto (la línea se descarta entera)."""
    texto = unicodedata.normalize('NFC', texto).translate(_SUSTITUCIONES)
    texto = _ESPACIOS.sub(' ', texto).strip()
    if not texto:
        return None
    for c in texto:
        if c not in CARACTER_A_INDICE:
            return None
    return texto


def codificar(texto):
    return [CARACTER_A_INDICE[c] for c in texto]


def decodificar_ctc(indices):
    """Salida de la red (índices por paso de tiempo) -> texto: junta repetidos y quita el blank."""
    salida, previo = [], 0
    for i in indices:
        if i != previo and i != 0:
            salida.append(INDICE_A_CARACTER[i])
        previo = i
    return ''.join(salida)


if __name__ == '__main__':
    print(f'{len(ALFABETO)} signos + blank = {N_CLASES} clases')
    print(ALFABETO)
