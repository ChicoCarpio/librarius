"""Extracción de líneas de texto con su posición desde páginas de PDF digitales (pypdfium2), compartida por el banco de pruebas y el
entrenamiento de Librarius. La etiqueta de cada línea es el texto exacto del PDF.

lineas_de_pagina(pagina, escala, minimo=8) -> [(texto, (x0, y0, x1, y1) en píxeles de la página dibujada a esa escala)]
Reglas aprendidas con el banco (2026-11-12): las letras se juntan por altura y no por el orden del PDF (no viene en orden de lectura);
la puntuación se reparte después por posición (sus cajas son chicas y a veces miden como una letra); se usan los espacios del propio PDF.
"""
LIGADURAS = str.maketrans({'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st'})
DPI = 200
MARGEN = 8


def lineas_de_pagina(pagina, escala, minimo=8):
    """[(texto, (x0, y0, x1, y1) en píxeles)]. Junta TODAS las letras de la página por su altura (el texto interno del
    PDF no siempre viene en orden de lectura), las ordena de izquierda a derecha y corta solo en los huecos grandes
    (separación entre columnas)."""
    tp = pagina.get_textpage()
    alto_pagina = pagina.get_height()
    letras, espacios = [], []
    for i in range(tp.count_chars()):
        c = tp.get_text_range(i, 1)
        if c == ' ':                              # los espacios propios del PDF (sin alto: solo su posición)
            izq, aba, _, _ = tp.get_charbox(i)
            espacios.append((izq, aba))
            continue
        if c in ('\r', '\n', '\x00', '\ufffe') or c.isspace():
            continue
        izq, aba, der, arr = tp.get_charbox(i)
        if arr - aba <= 0:                       # las comas y puntos de algunos PDF traen ancho cero: se conservan
            continue
        letras.append((c, izq, aba, der, arr))
    if not letras:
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
    # Cada signo pequeño va a la fila cuyo alto lo contiene (con algo de margen) y cuyo ancho lo cubre.
    cajas = []
    for fila in filas:
        alto = sorted(x[4] - x[2] for x in fila)[len(fila) // 2]
        cajas.append((min(x[2] for x in fila) - 0.25 * alto, max(x[4] for x in fila) + 0.25 * alto,
                      min(x[1] for x in fila) - 0.5 * alto, max(x[3] for x in fila) + 0.5 * alto))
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
            if len(texto) >= minimo:
                lineas.append((texto, (x0 * escala, (alto_pagina - y1) * escala, x1 * escala, (alto_pagina - y0) * escala)))
    return lineas
