"""Extracción de líneas de texto con su posición desde páginas de PDF digitales (pypdfium2), compartida por el banco de pruebas y el
entrenamiento de Librarius. La etiqueta de cada línea es el texto exacto del PDF.

lineas_de_pagina(pagina, escala, minimo=8) -> [(texto, (x0, y0, x1, y1) en píxeles de la página dibujada a esa escala)]
Reglas aprendidas con el banco: las letras se juntan por altura y no por el orden del PDF (no viene en orden de lectura);
la puntuación se reparte después por posición (sus cajas son chicas y a veces miden como una letra); se usan los espacios del propio PDF.
 Las posiciones se llevan a la página TAL COMO SE DIBUJA (recorte y giro incluidos): antes quedaban corridas en las páginas con recorte
desplazado o giradas y aparecían líneas de texto fuera de la hoja. El texto fuera de la hoja se ignora; si más del 5 % de las letras se ve de lado o
de cabeza, la página no se usa (las líneas se juntan por altura y ese texto quedaría sin caja o con una caja falsa).
"""
import ctypes
import math

import pypdfium2.raw as pdfium_c
from pypdfium2 import PdfiumError

LIGADURAS = str.maketrans({'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st'})
DPI = 200
MARGEN = 8
MAX_DE_LADO = 0.05


class _Vista:
    """Pasa puntos de las coordenadas internas del PDF a la página dibujada: x hacia la derecha e y hacia ARRIBA desde el borde inferior visible.

    Es una cuenta exacta a partir de la caja visible y el giro (no FPDF_PageToDevice, que devuelve enteros: centésimas de punto de diferencia
    bastan para partir las líneas de otra manera). En una página sin recorte desplazado ni giro no cambia nada."""

    def __init__(self, pagina):
        self.ancho, self.alto = pagina.get_size()
        self.izq, self.aba, self.der, self.arr = pagina.get_bbox()
        self.giro = pagina.get_rotation() % 360

    def punto(self, x, y):
        if self.giro == 90:
            return y - self.aba, self.der - x
        if self.giro == 180:
            return self.der - x, self.arr - y
        if self.giro == 270:
            return self.arr - y, x - self.izq
        return x - self.izq, y - self.aba

    def caja(self, izq, aba, der, arr):
        (x0, y0), (x1, y1) = self.punto(izq, aba), self.punto(der, arr)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def dentro(self, x, y):
        return -1 <= x <= self.ancho + 1 and -1 <= y <= self.alto + 1

    def derecha(self, tp, i):
        """¿La letra i se ve al derecho (a menos de 15° de la horizontal)?"""
        m = pdfium_c.FS_MATRIX()
        ox, oy = ctypes.c_double(), ctypes.c_double()
        if not (pdfium_c.FPDFText_GetMatrix(tp.raw, i, m) and pdfium_c.FPDFText_GetCharOrigin(tp.raw, i, ox, oy)):
            return True
        n = math.hypot(m.a, m.b)
        if n == 0:
            return True
        (x0, y0), (x1, y1) = self.punto(ox.value, oy.value), self.punto(ox.value + 100 * m.a / n, oy.value + 100 * m.b / n)
        return abs(math.degrees(math.atan2(y1 - y0, x1 - x0))) < 15


SUPER = dict(zip('0123456789+-−–=()noa', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻⁼⁽⁾ⁿºª'))
SUB = dict(zip('0123456789+-−–=()', '₀₁₂₃₄₅₆₇₈₉₊₋₋₋₌₍₎'))


def _cuerpo_y_base(tp, i, vista):
    """(cuerpo real de la letra, altura de su línea base en la página vista)."""
    m, ox, oy = pdfium_c.FS_MATRIX(), ctypes.c_double(), ctypes.c_double()
    if not (pdfium_c.FPDFText_GetMatrix(tp.raw, i, m) and pdfium_c.FPDFText_GetCharOrigin(tp.raw, i, ox, oy)):
        return 0.0, 0.0
    return pdfium_c.FPDFText_GetFontSize(tp.raw, i) * math.hypot(m.c, m.d), vista.punto(ox.value, oy.value)[1]


def _mediana(valores):
    return sorted(valores)[len(valores) // 2]


def _unir_volados(filas):
    """Los superíndices y subíndices que quedaron como fila aparte vuelven a la línea que tienen al lado."""
    orden = sorted(filas, key=len, reverse=True)
    quedan = []
    for fila in orden:
        cuerpo = _mediana([l[5] for l in fila])
        sueltas = []
        for l in sorted(fila, key=lambda l: l[1]):                                    # de izquierda a derecha: en «10» el 0 se pega al 1
            destino = None
            for otra in quedan:
                c = otra['cuerpo']
                if not 0 < l[5] < 0.8 * c or not -0.4 * c <= l[6] - otra['linea'] <= 0.65 * c:
                    continue
                if any(min(l[3], v[3]) - max(l[1], v[1]) > 0.3 * (l[3] - l[1]) for v in otra['base']):
                    continue                                                       # encima o debajo de otra letra: es de otro renglón
                if any(-0.2 * c <= l[1] - v[3] <= 0.6 * c for v in otra['base']):     # justo a la derecha de una letra (o de otro volado)
                    destino = otra
                    break
            if destino is None:
                sueltas.append(l)
            else:
                destino['fila'].append(l)
                destino['base'].append(l)
        if sueltas:
            quedan.append({'fila': list(sueltas), 'base': list(sueltas), 'cuerpo': cuerpo,
                           'linea': _mediana([l[6] for l in sueltas])})
    return [q['fila'] for q in quedan]


def _marcar_volados(fila):
    """Cambia la cifra o signo volado por su carácter (x2 -> x²). Lo que no tiene carácter propio (2ᵉ, 1ˢᵗ) se marca con U+FFFD: esa línea no sirve."""
    cuerpo, base = _mediana([l[5] for l in fila]), _mediana([l[6] for l in fila])
    if cuerpo <= 0:
        return fila
    orden = sorted(fila, key=lambda l: l[1])
    encimadas = sum(a[3] - s[1] > 0.5 * min(a[3] - a[1], s[3] - s[1]) for a, s in zip(orden, orden[1:]))
    volado_encimado = any(0 < min(a[5], s[5]) < 0.8 * cuerpo and a[3] - s[1] > 0.35 * min(a[3] - a[1], s[3] - s[1]) for a, s in zip(orden, orden[1:]))
    if volado_encimado or encimadas > max(1, 0.04 * len(fila)):                                         # dos renglones mezclados en uno: la etiqueta no vale
        return [('\ufffd', *l[1:]) for l in fila]
    nueva = []
    for l in fila:
        c = l[0]
        if 0 < l[5] < 0.8 * cuerpo and (c.isalnum() or c in SUPER):
            sube = (l[6] - base) / cuerpo
            if sube > 0.15:
                c = SUPER.get(c, '\ufffd')
            elif sube < -0.06:
                c = SUB.get(c, '\ufffd')
        nueva.append((c, *l[1:]))
    return nueva


def es_escaneada(pagina):
    """¿Es la foto de una hoja con el texto de otro OCR escondido detrás? Ese texto trae errores de lectura («20!Jm», «oolliaiona»): no sirve de etiqueta."""
    ancho, alto = pagina.get_size()
    textos = escondidos = 0
    for o in pagina.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE, pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=3):
        if o.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
            textos += 1
            escondidos += pdfium_c.FPDFTextObj_GetTextRenderMode(o.raw) == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
            continue
        try:
            x0, y0, x1, y1 = o.get_bounds()
        except PdfiumError:
            continue
        if (min(x1, ancho) - max(x0, 0)) * (min(y1, alto) - max(y0, 0)) > 0.9 * ancho * alto and x1 > 0 and y1 > 0:
            return True
    return escondidos > 0.3 * max(1, textos)


def _letra_del_pdf(tp, i, c):
    """Con volados=True: lo que se VE en la posición i. El guion de fin de renglón, que PDFium entrega como U+FFFE, vuelve a ser «-»; lo que se ve pero
    no se sabe qué es (sin código, código de control, tabla de letras rota) y el «_», que la limpieza borra, quedan como U+FFFD."""
    if c in ('\ufffe', '\x02') and pdfium_c.FPDFText_IsHyphen(tp.raw, i) == 1:
        return '-'
    if pdfium_c.FPDFText_IsGenerated(tp.raw, i) == 1:
        return c                                                     # espacios y saltos que agrega PDFium: no tienen dibujo
    if c in ('', '_', '\ufffe') or ord(c[0]) < 32 or 127 <= ord(c[0]) < 160 or (not c.isspace() and pdfium_c.FPDFText_HasUnicodeMapError(tp.raw, i) == 1):
        return '\ufffd'
    return c


def _espacios_en_su_sitio(espacios, por_indice):
    """Cada espacio, entre las dos letras que separa. La posición que da PDFium puede caer detrás de la letra siguiente («proofv ariable»: la v se mete
    bajo la f) o en cualquier parte de la página."""
    salida = []
    for i, x, y in espacios:
        a, b = por_indice.get(i - 1), por_indice.get(i + 1)
        if a and b and a[1] < b[1] and min(a[4], b[4]) > max(a[2], b[2]) - 0.5 * max(a[4] - a[2], b[4] - b[2]):
            x, y = (a[1] + b[1]) / 2, (max(a, b, key=lambda l: l[4] - l[2])[2] + max(a, b, key=lambda l: l[4] - l[2])[4]) / 2
        salida.append((x, y))
    return salida


ALTAS, COLGANTES, BAJAS = set('bdfhklij'), set('gpy'), set('acemnorsuvwxz')


def _en_versalitas(trozo):
    """¿Hay minúsculas del PDF dibujadas como mayúsculas pequeñas? (la b tan baja como la a, la p sin rabo). La etiqueta diría «introduction» donde
    se lee INTRODUCTION."""
    bajas = [(l[4] - l[6]) / l[5] for l in trozo if l[0] in BAJAS and l[5] > 0]
    if not bajas:
        return False
    x = _mediana(bajas)
    return sum((l[0] in ALTAS and (l[4] - l[6]) / l[5] < 1.12 * x) or (l[0] in COLGANTES and (l[2] - l[6]) / l[5] > -0.06) for l in trozo if l[5] > 0) >= 2


def _falta_algo(trozo, caja, letras, margen):
    """¿Se ve dentro del recorte de la línea una letra que no está en su etiqueta (un volado sin dueño, la barra de una fracción, otra fila)? ¿O un
    acento suelto encima de una letra («d´efinir»)?"""
    x0, y0, x1, y1 = caja
    propias = {l[7] for l in trozo}
    for l in letras:
        if l[-1] not in propias and y0 <= (l[2] + l[4]) / 2 <= y1 and min(l[3], x1 + margen) - max(l[1], x0 - margen) > 0.5:
            return True
    for s in trozo:
        if s[0] in '´`^~¨¯' and any(l[0].isalpha() and min(l[3], s[3]) - max(l[1], s[1]) > 0.5 * (s[3] - s[1]) for l in trozo):
            return True
    return False


def lineas_de_pagina(pagina, escala, minimo=8, volados=False):
    """[(texto, (x0, y0, x1, y1) en píxeles)]. Junta TODAS las letras de la página por su altura (el texto interno del
    PDF no siempre viene en orden de lectura), las ordena de izquierda a derecha y corta solo en los huecos grandes
    (separación entre columnas). volados=True (lectores con símbolos): los superíndices y subíndices van en la etiqueta con su
    carácter; sin eso se perdían o salían como cifras normales. Además la etiqueta dice todo lo que se ve en el recorte: guion de fin de renglón,
    espacios en su sitio; una línea con algo que no se puede etiquetar trae U+FFFD y limpiar_linea la descarta. Versus no lo usa: sus cajas no cambian."""
    tp = pagina.get_textpage()
    vista = _Vista(pagina)
    alto_pagina = vista.alto
    letras, espacios, de_lado = [], [], 0
    por_indice, giradas = {}, []                  # solo con volados
    for i in range(tp.count_chars()):
        c = tp.get_text_range(i, 1)
        if c == ' ':                              # los espacios propios del PDF (sin alto: solo su posición)
            izq, aba, _, _ = tp.get_charbox(i)
            espacios.append((i, *vista.punto(izq, aba)) if volados else vista.punto(izq, aba))
            continue
        if volados:
            c = _letra_del_pdf(tp, i, c)
        if c in ('\r', '\n', '\x00', '\ufffe') or c.isspace():
            continue
        izq, aba, der, arr = tp.get_charbox(i)
        if arr - aba <= 0:                       # las comas y puntos de algunos PDF traen ancho cero: se conservan
            continue
        izq, aba, der, arr = vista.caja(izq, aba, der, arr)
        if not vista.dentro((izq + der) / 2, (aba + arr) / 2):
            continue
        if not vista.derecha(tp, i):
            de_lado += 1
            giradas.append((c, izq, aba, der, arr, None))
            continue
        letras.append((c, izq, aba, der, arr, *((*_cuerpo_y_base(tp, i, vista), i) if volados else ())))
        por_indice[i] = letras[-1]
    if volados:
        espacios = _espacios_en_su_sitio(espacios, por_indice)
    if not letras or de_lado > MAX_DE_LADO * (len(letras) + de_lado):
        return []
    # Las letras y cifras forman las líneas; la puntuación (coma, punto, apóstrofe, guion, comillas, dos puntos) se reparte
    # después por posición. Por tamaño no sirve: en algunas páginas un apóstrofe mide como una letra chica.
    grandes = [l for l in letras if l[0].isalnum() or l[0] in '()[]{}«»/|%&$€£@#*+=<>°§ºª¿¡']
    pequenas = [l for l in letras if not (l[0].isalnum() or l[0] in '()[]{}«»/|%&$€£@#*+=<>°§ºª¿¡')]
    if not grandes:
        return []
    grandes.sort(key=lambda l: -(l[2] + l[4]) / 2)                      # de arriba hacia abajo
    filas, actual = [], [grandes[0]]
    for l in grandes[1:]:
        cy = (l[2] + l[4]) / 2
        medio = sum((x[2] + x[4]) / 2 for x in actual) / len(actual)
        alto = sorted(x[4] - x[2] for x in actual)[len(actual) // 2]
        if abs(cy - medio) <= 0.45 * alto:
            actual.append(l)
        else:
            filas.append(actual)
            actual = [l]
    filas.append(actual)
    if volados:
        filas = [_marcar_volados(f) for f in _unir_volados(filas)]
    # Cada signo pequeño va a la fila cuyo alto lo contiene (con algo de margen) y cuyo ancho lo cubre.
    cajas = []
    lado = 1.0 if volados else 0.5                # el guion o el punto del final caen a veces más lejos
    for fila in filas:
        alto = sorted(x[4] - x[2] for x in fila)[len(fila) // 2]
        cajas.append((min(x[2] for x in fila) - 0.25 * alto, max(x[4] for x in fila) + 0.25 * alto,
                      min(x[1] for x in fila) - lado * alto, max(x[3] for x in fila) + lado * alto))
    for l in pequenas:
        cy, cx = (l[2] + l[4]) / 2, (l[1] + l[3]) / 2
        mejor, distancia = None, None
        for k, (y0, y1, x0, x1) in enumerate(cajas):
            if y0 <= cy <= y1 and x0 <= cx <= x1:
                d = abs(cy - (y0 + y1) / 2)
                if distancia is None or d < distancia:
                    mejor, distancia = k, d
        if mejor is not None:
            filas[mejor].append(l)
    if volados:                                       # el menos volado (g⁻¹) llega con los signos pequeños
        for k, fila in enumerate(filas):
            cuerpo, base = _mediana([l[5] for l in fila]), _mediana([l[6] for l in fila])
            filas[k] = [('⁻' if l[6] - base > 0.15 * cuerpo else '₋', *l[1:]) if l[0] in '-−–' and 0 < l[5] < 0.8 * cuerpo and not -0.06 * cuerpo <= l[6] - base <= 0.15 * cuerpo else l
                        for l in fila]
    lineas = []
    for fila in filas:
        fila.sort(key=lambda l: l[1])
        alto = sorted(x[4] - x[2] for x in fila)[len(fila) // 2]
        trozo = [fila[0]]
        trozos = []
        for l in fila[1:]:
            if l[1] - trozo[-1][3] > 1.3 * alto:                    # hueco de columna
                trozos.append(trozo)
                trozo = [l]
            else:
                trozo.append(l)
        trozos.append(trozo)
        for t in trozos:
            x0, x1 = min(l[1] for l in t), max(l[3] for l in t)
            y0, y1 = min(l[2] for l in t), max(l[4] for l in t)
            # Espacios del propio PDF que caen sobre esta línea; solo si faltan se adivinan por un hueco grande.
            elementos = [(l[1], l[3], l[0]) for l in t]
            elementos += [(x, x, ' ') for x, y in espacios if x0 - 0.5 * alto <= x <= x1 + 0.5 * alto and y0 <= y <= y1]
            elementos.sort(key=lambda e: e[0])
            texto, derecha = '', None
            for izq, der, c in elementos:
                if c == ' ':
                    if texto and not texto.endswith(' '):
                        texto += ' '
                    continue
                if texto and not texto.endswith(' ') and derecha is not None and izq - derecha > 0.5 * alto:
                    texto += ' '
                texto += c
                derecha = der
            texto = texto.strip()
            if volados and (_en_versalitas(t) or _falta_algo(t, (x0, y0, x1, y1), letras + giradas, MARGEN / escala)):
                texto += '\ufffd'
            if len(texto) >= minimo:
                lineas.append((texto, (x0 * escala, (alto_pagina - y1) * escala, x1 * escala, (alto_pagina - y0) * escala)))
    return lineas
