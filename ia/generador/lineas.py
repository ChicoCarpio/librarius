"""Generador de imágenes de líneas de texto para entrenar el reconocedor de Librarius.

Una muestra = una línea de texto real del corpus dibujada con una tipografía libre (OFL/Apache) y degradada como un
escaneo de oficina: baja resolución, desenfoque, ruido, sombras, contraste, 1 bit, trazo engrosado o adelgazado, manchas,
transparencia de la hoja de atrás, rayas del escáner, JPEG. Sale siempre a 32 px de alto (el ancho sigue la proporción).
La inclinación residual es chica (±3°): enderezar la página y las líneas es trabajo del detector, no del reconocedor.

  Generador(pozo).lote(n, rng, largo=(20, 60), degradar=True) -> (lista de arreglos uint8 de 32×W, lista de textos, idiomas)
"""
import json
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)      # cada proceso del entrenamiento usa 1 hilo de OpenCV: con 16 procesos y los hilos por defecto se estorban (en la RTX 3500 PC: 1225 contra 2696 líneas/s)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alfabeto  # noqa: E402
if alfabeto.CON_SIMBOLOS_V6:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import simbolos  # noqa: E402
# arreglos de líneas cuya imagen no decía lo de la etiqueta. Solo para el entrenamiento de los lectores con
# símbolos: el banco de símbolos y las recetas de los alfabetos anteriores dibujan exactamente lo mismo que antes. Prueba: probar-etiquetas.py
CORREGIDO = alfabeto.CON_SIMBOLOS_V6 and not simbolos.BANCO

ALTO = int(os.environ.get('LIBRARIUS_ALTO', 32))              # 32 (E1 a E3) o 24 (Librarius Phone, E4)
ANCHO_MAX = max(1500, int(40 * ALTO)) if alfabeto.FAMILIA == 'eo1' else 1500      # EO1: cada carácter mide casi tanto como el alto de la línea
RAIZ_TIP = Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/tipografias')
PESOS_CATEGORIA = {'SERIF': 0.42, 'SANS_SERIF': 0.40, 'MONOSPACE': 0.08, 'DISPLAY': 0.06}  # sin HANDWRITING (etapa aparte)
PESOS_IDIOMA = {'es': 0.22, 'it': 0.18, 'pt': 0.14, 'en': 0.16, 'fr': 0.15, 'de': 0.15}
if alfabeto.MODO == 'dee':      # DEE1/DEE2 (descartados): los 6 viejos conservan casi la mitad (que no empeoren), los latinos nuevos 0,30 y los cirílicos 0,25
    _viejos = {i: p * 0.45 / sum(PESOS_IDIOMA.values()) for i, p in PESOS_IDIOMA.items()}
    _latinos = list(alfabeto.IDIOMAS_LATINOS_EE1)
    _cirilicos = {'ru': 0.10, 'uk': 0.05, 'bg': 0.04, 'sr': 0.03, 'be': 0.015, 'mk': 0.015}
    PESOS_IDIOMA = {**_viejos, **{i: 0.30 / len(_latinos) for i in _latinos}, **_cirilicos}
elif alfabeto.FAMILIA == 'eo1':     # EO1: chino, japonés y coreano
    PESOS_IDIOMA = {'zh': 0.42, 'ja': 0.34, 'ko': 0.24}
elif alfabeto.FAMILIA == 'ec1':     # EC1: solo cirílicos; en, de y fr con poco peso para las palabras en latino dentro de un texto cirílico
    PESOS_IDIOMA = {'ru': 0.34, 'uk': 0.17, 'bg': 0.13, 'sr': 0.13, 'be': 0.07, 'mk': 0.06, 'en': 0.04, 'de': 0.03, 'fr': 0.03}
elif alfabeto.FAMILIA == 'ee1':     # EE1 nuevo: solo europeos latinos; los más débiles de la prueba de EE2 pesan el doble
    _pesos = {i: (2.0 if i in ('sv', 'no', 'pl', 'et', 'tr', 'sl') else 1.0) for i in alfabeto.IDIOMAS_LATINOS_EE1}
    PESOS_IDIOMA = {i: p / sum(_pesos.values()) for i, p in _pesos.items()}
# EE2 (LIBRARIUS_EXPERIMENTO=ee2): EE1 confundía las letras con signos entre sí (ł→l, å→ä, ø→o, ż→ž...) y leía mal sv, no, pl, et, tr y sl.
# Cambios, solo en el muestreo (misma arquitectura): (1) en el 60 % de las líneas se exige una letra con signo de la lista del idioma, elegida
# al azar entre TODAS las de la lista (las raras aparecen tanto como las comunes); (2) los idiomas peor leídos pesan el doble.
EN_EE2 = os.environ.get('LIBRARIUS_EXPERIMENTO', '').lower() == 'ee2'
PROB_ESPECIAL = 0.60
ESPECIALES = {
    'nl': 'ëïéèêüöäáóúíç', 'sv': 'åäöÅÄÖé', 'da': 'æøåÆØÅé', 'no': 'æøåÆØÅéèô', 'fi': 'äöÄÖå', 'pl': 'ąćęłńóśźżĄĆĘŁŃÓŚŹŻ',
    'cs': 'áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ', 'sk': 'áäčďéíĺľňóôŕšťúýžÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽ', 'hu': 'áéíóöőúüűÁÉÍÓÖŐÚÜŰ',
    'ro': 'ăâîșțşţĂÂÎȘȚ', 'tr': 'çğıöşüİÇĞÖŞÜ', 'ca': 'àçéèíïòóúüÀÇÉÈÍÏÒÓÚÜ', 'hr': 'čćđšžČĆĐŠŽ', 'sl': 'čšžČŠŽ',
    'lt': 'ąčęėįšųūžĄČĘĖĮŠŲŪŽ', 'lv': 'āčēģīķļņšūžĀČĒĢĪĶĻŅŠŪŽ', 'et': 'äõöüšžÄÕÖÜŠŽ',
    # cirílico (EC1): las letras que más se confunden o menos aparecen
    'ru': 'ёъыэщцфжшчюяЁЪЫЭЩЦФЖШЧЮЯ', 'uk': 'єіїґЄІЇҐщцфжшчюя', 'be': 'ўіёЎІЁыэщцфжшчюя', 'bg': 'ъщцфжшчюяЪЩЦФЖШЧЮЯ',
    'sr': 'ђјљњћџЂЈЉЊЋЏжшчцф', 'mk': 'ѓѕјљњќџЃЅЈЉЊЌЏжшчцф',
}
DOBLE_PESO_EE2 = ('sv', 'no', 'pl', 'et', 'tr', 'sl')
if alfabeto.MODO == 'dee' and EN_EE2:
    _latinos = list(alfabeto.IDIOMAS_LATINOS_EE1)
    _pesos = {i: (2.0 if i in DOBLE_PESO_EE2 else 1.0) for i in _latinos}
    _suma = sum(_pesos.values())
    _cirilicos = {'ru': 0.07, 'uk': 0.04, 'bg': 0.03, 'sr': 0.02, 'be': 0.02, 'mk': 0.02}      # 0,20 en total (con EE1 sacaban 0,25 y ya leían bien)
    PESOS_IDIOMA = {**{i: 0.80 * p / _suma for i, p in _pesos.items()}, **_cirilicos}
OBLIGATORIOS = set(alfabeto.ASCII[1:] + 'áéíóúüñÁÉÍÓÚÜÑ¿¡àèìòùÀÈÌÒÙâêîôûãõçÇäëïöÄËÏÖß«»“”‘’–—…')


class Tipografias:
    def __init__(self):
        indice = json.loads((RAIZ_TIP / ('indice-cjk-eo7.json' if alfabeto.MODO == 'eo7' else 'indice-cjk.json' if alfabeto.FAMILIA == 'eo1' else 'indice.json')).read_text(encoding='utf-8'))      # EO1: solo fuentes que dibujan CJK (extra/indice-cjk.py)
        if alfabeto.CON_SIMBOLOS_V6:                  # las familias apartadas son solo del banco de medida
            indice = [i for i in indice if simbolos.sirve(i['archivo'])]
            for i in indice:                          # dibujos equivocados: esa fuente no sirve para ese signo
                malos = simbolos.MALOS.get(i['archivo'])
                if malos:
                    i['ext'] = ''.join(c for c in i.get('ext', '') if c not in malos)
                    i['malos'] = frozenset(malos)
        if CORREGIDO:
            ilegibles, sin_minusculas, versalitas = (set(simbolos.FUENTES_MALAS[k]) for k in ('ilegibles', 'sin_minusculas', 'versalitas'))
            indice = [i for i in indice if i['archivo'] not in ilegibles]
            for i in indice:
                i['sin_minusculas'] = i['archivo'] in sin_minusculas
                i['versalitas'] = i['archivo'] in versalitas
        if alfabeto.CON_SIMBOLOS_V6:
            simbolos.buscar_escasos(indice, OBLIGATORIOS)
        self.por_categoria = {c: [i for i in indice if i['categoria'] == c] for c in PESOS_CATEGORIA}
        self.categorias = list(PESOS_CATEGORIA)
        p = np.array([PESOS_CATEGORIA[c] for c in self.categorias])
        self.p = p / p.sum()
        self.cache, self.exts = {}, {}

    def elegir(self, rng):
        lista = self.por_categoria[self.categorias[rng.choice(len(self.categorias), p=self.p)]]
        while not lista:
            lista = self.por_categoria[self.categorias[rng.choice(len(self.categorias), p=self.p)]]
        return lista[int(rng.integers(len(lista)))]

    def fuente(self, entrada, tam, rng):
        clave = (entrada['archivo'], tam)
        f = self.cache.get(clave)
        if f is None:
            if len(self.cache) > 600:
                self.cache.clear()
            origen = io.BytesIO(entrada['datos']) if 'datos' in entrada else str(RAIZ_TIP / entrada['archivo'])
            f = ImageFont.truetype(origen, tam)
            self.cache[clave] = f
        if entrada['variable']:                       # peso al azar dentro del rango de la fuente variable
            try:
                valores = []
                for eje in f.get_variation_axes():
                    nombre = eje['name'].decode() if isinstance(eje['name'], bytes) else str(eje['name'])
                    valores.append(rng.uniform(eje['minimum'], eje['maximum']) if 'eight' in nombre else eje['default'])
                f.set_variation_by_axes(valores)
            except Exception:
                pass
        return f

    def soporta(self, entrada, texto):
        """¿La fuente trae los signos poco comunes del texto (½, α, ≤, ł…)? Los obligatorios ya están verificados en el índice."""
        if entrada.get('malos') and entrada['malos'] & set(texto):
            return False
        if entrada.get('sin_minusculas') and any(c.islower() for c in texto):      # dibuja «a» como «A»: la etiqueta diría minúscula
            return False
        if entrada.get('versalitas') and any(c.islower() for c in texto) and not any(c.isupper() for c in texto):
            return False                                              # sin una mayúscula al lado no se nota que son versalitas
        extras = set(texto) - OBLIGATORIOS
        if not extras:
            return True
        conjunto = self.exts.get(entrada['archivo'])
        if conjunto is None:
            conjunto = self.exts[entrada['archivo']] = frozenset(entrada.get('ext', ''))
        return extras <= conjunto

    def elegir_para(self, rng, texto):
        """Una fuente (al azar según el peso de su categoría) que sepa dibujar TODO el texto; None si no hay ninguna."""
        if not CORREGIDO and not (set(texto) - OBLIGATORIOS):
            return self.elegir(rng)
        for _ in range(60):
            entrada = self.elegir(rng)
            if self.soporta(entrada, texto):
                return entrada
        candidatas = [e for lista in self.por_categoria.values() for e in lista if self.soporta(e, texto)]   # búsqueda completa, rara
        return candidatas[int(rng.integers(len(candidatas)))] if candidatas else None


# ---------------------------------------------------------------- degradaciones

def _girar(a, grados):
    h, w = a.shape
    if CORREGIDO:
        # Una línea larga girada 2 o 3 grados perdía las puntas por arriba y por abajo (el 13 % de las dibujadas y el 7 % de las de PDF) y la
        # etiqueta seguía completa. Se agrega papel arriba y abajo hasta que las puntas pierdan como mucho un quinto del alto.
        sube = w / 2 * np.sin(np.radians(abs(grados)))
        if sube > 0.7 * h:                                            # líneas larguísimas: menos giro en vez de una letra diminuta
            grados, sube = grados * 0.7 * h / sube, 0.7 * h
        falta = int(np.ceil(sube - 0.2 * h))
        if falta > 0:
            papel = int(np.median(np.concatenate([a[:2].ravel(), a[-2:].ravel(), a[:, :2].ravel(), a[:, -2:].ravel()])))
            a = np.pad(a, ((falta, falta), (0, 0)), constant_values=papel)
            h = a.shape[0]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _cizalla(a, factor):
    h, w = a.shape
    m = np.float32([[1, factor, -factor * h / 2], [0, 1, 0]])
    return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def degradar(a, rng):
    """Defectos de escáner sobre una línea en escala de grises (uint8)."""
    h, w = a.shape
    if rng.random() < 0.45:                                           # pocos DPI
        f = rng.uniform(0.3, 0.9)
        a = cv2.resize(a, (max(8, int(w * f)), max(6, int(h * f))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        a = _girar(a, rng.uniform(-3, 3))
    if rng.random() < 0.15:
        a = _cizalla(a, rng.uniform(-0.15, 0.15))
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 1.6))
    elif rng.random() < 0.08:                                         # desenfoque de movimiento
        k = int(rng.integers(3, 8))
        nucleo = np.zeros((k, k), np.float32)
        nucleo[k // 2, :] = 1.0 / k
        a = cv2.filter2D(a, -1, nucleo)
    x = a.astype(np.float32)
    if rng.random() < 0.3:                                            # sombra suave (lomo, luz despareja)
        borde = np.linspace(rng.uniform(0, 70), rng.uniform(0, 70), x.shape[1], dtype=np.float32)
        x = x - borde[None, :]
    if rng.random() < 0.5:                                            # ruido del sensor
        x = x + rng.normal(0, rng.uniform(2, 14), x.shape).astype(np.float32)
    if rng.random() < 0.4:                                            # contraste y brillo
        x = (x - 128) * rng.uniform(0.5, 1.2) + 128 + rng.uniform(-30, 30)
    a = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.07:                                           # transparencia de la hoja de atrás
        fantasma = cv2.GaussianBlur(cv2.flip(a, 1), (0, 0), 1.5)
        a = np.minimum(a, (255 - rng.uniform(0.05, 0.25) * (255 - fantasma)).astype(np.uint8))
    if rng.random() < 0.25:                                           # 1 bit
        _, a = cv2.threshold(a, int(rng.integers(100, 175)), 255, cv2.THRESH_BINARY)
    if rng.random() < 0.3:                                            # trazo engrosado o adelgazado
        nucleo = np.ones((2, 2), np.uint8)
        a = cv2.erode(a, nucleo) if rng.random() < 0.5 else cv2.dilate(a, nucleo)
    if rng.random() < 0.3:                                            # motas de polvo
        for _ in range(int(rng.integers(1, 1 + max(2, a.size // 900)))):
            a[int(rng.integers(a.shape[0])), int(rng.integers(a.shape[1]))] = int(rng.integers(0, 90))
    if rng.random() < 0.05:                                           # raya vertical del escáner
        a[:, int(rng.integers(a.shape[1])):][:, :int(rng.integers(1, 3))] = int(rng.integers(120, 200))
    if rng.random() < 0.03:                                           # raya horizontal (línea de tabla)
        y = int(rng.integers(a.shape[0]))
        a[y:y + int(rng.integers(1, 3)), :] = int(rng.integers(0, 120))
    if rng.random() < 0.4:                                            # JPEG
        ok, codigo = cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 90))])
        if ok:
            a = cv2.imdecode(codigo, cv2.IMREAD_GRAYSCALE)
    return a


def a_alto_fijo(a):
    h, w = a.shape
    ancho = max(8, round(w * ALTO / h))
    interpolacion = cv2.INTER_AREA if h > ALTO else cv2.INTER_CUBIC
    return cv2.resize(a, (ancho, ALTO), interpolation=interpolacion)


# ---------------------------------------------------------------- generador

GRIEGAS = 'αβγδεζηθλμνπρστφχψωΔΘΛΠΣΦΨΩ'
NOMBRES_EXT = ['Dvořák', 'Łukasz', 'Erdős', 'Şahin', 'Çelik', 'İstanbul', 'Gödel', 'Poincaré', 'Śląsk', 'Zeeman', 'Brünn', 'Beneš', 'Wrocław']


PALABRAS_E7 = ('Sí', 'No', 'Total', 'Pagado', 'Pendiente', 'Listo', 'Nota', 'Yes', 'Done', 'Ok', 'Precio', 'Subtotal')


def fragmento_signos_e7(rng):
    """Un trozo corto con los signos de E7: montos en colones y otras monedas, casillas y viñetas de formularios, abreviaturas,
    fracciones, superíndices y flechas (facturas, recibos y formularios, que antes salían con ₡ leído como C)."""
    n = lambda: str(int(rng.integers(0, 100)))
    monto = lambda: f'{int(rng.integers(1, 999))}.{int(rng.integers(0, 1000)):03d},{int(rng.integers(0, 100)):02d}' if rng.random() < 0.6 else f'{int(rng.integers(1, 9999))},{int(rng.integers(0, 100)):02d}'
    w = lambda: PALABRAS_E7[int(rng.integers(len(PALABRAS_E7)))]
    sup = lambda: '⁵⁶⁷⁸⁹'[int(rng.integers(5))]
    plantillas = [
        lambda: f'₡{monto()}', lambda: f'₡ {monto()}', lambda: f'¢{monto()}', lambda: f'{n()}¢', lambda: f'¥{monto()}', lambda: f'₩{monto()}',
        lambda: f'₹{monto()}', lambda: f'₽{monto()}', lambda: f'₱{monto()}', lambda: f'₿ 0,0{n()}', lambda: f'№ {n()}{n()}', lambda: f'℅ {w()}',
        lambda: f'{n()} ÷ {n()}', lambda: '⅓', lambda: '⅔', lambda: '⅛', lambda: f'{n()}⅓', lambda: f'x{sup()}', lambda: f'10{sup()}', lambda: f'{n()}{sup()}',
        lambda: f'↑ {n()} %', lambda: f'↓ {n()} %', lambda: f'⇐ {w()}', lambda: f'‹{w()}›', lambda: f'‚{w()}‘',
        lambda: f'☐ {w()}', lambda: f'☑ {w()}', lambda: f'☒ {w()}', lambda: f'☐ Sí ☑ No', lambda: f'✓ {w()}', lambda: f'✗ {w()}', lambda: '✓', lambda: '✗',
        lambda: f'● {w()}', lambda: f'○ {w()}', lambda: f'■ {w()}', lambda: f'□ {w()}', lambda: f'◆ {w()}', lambda: f'◇ {w()}',
        lambda: '★' * int(rng.integers(1, 6)) + '☆' * int(rng.integers(0, 5)), lambda: f'{w()}: ₡{monto()}',
    ]
    return plantillas[int(rng.integers(len(plantillas)))]()


def fragmento_simbolos(rng):
    """Un trozo corto con letras griegas, símbolos matemáticos o apellidos con letras poco comunes (para que Librarius los conozca)."""
    if alfabeto.CON_SIGNOS_E7 and rng.random() < 0.6:                 # E7 y la segunda generación (EE2, EC2, EO2): la mayoría de los trozos con los signos nuevos
        return fragmento_signos_e7(rng)
    n = lambda: str(int(rng.integers(0, 100)))
    g = lambda: GRIEGAS[int(rng.integers(len(GRIEGAS)))]
    v = lambda: 'xyzabcnpqrt'[int(rng.integers(11))]
    op = lambda: ['≤', '≥', '≠', '≈', '=', '<', '>', '→', '∈', '±', '×', '÷', '∝', '≡'][int(rng.integers(14))]
    plantillas = [
        lambda: g(), lambda: f'{g()} = {n()}', lambda: f'{g()} {op()} {n()}', lambda: f'Δ{v()}', lambda: f'{g()}{g()}',
        lambda: f'{n()} {op()} {n()}', lambda: f'{v()} {op()} {n()}', lambda: f'√{n()}', lambda: f'{v()}² + {v()}²',
        lambda: f'R² = 0,{n()}', lambda: f'{n()}°', lambda: f'{n()} °C', lambda: f'∑ {v()}', lambda: '∞',
        lambda: f'p < 0,0{int(rng.integers(1, 10))}', lambda: f'{n()} µm', lambda: f'{n()} ‰', lambda: f'{v()} ∈ {v().upper()}',
        lambda: f'f({v()}) = {v()}²', lambda: f'{n()}³', lambda: f'{n()}{n()}¹', lambda: f'{g()}′', lambda: f'∫ {v()}',
        lambda: f'{v()} ≤ {g()}', lambda: f'∂{v()}', lambda: f'• {n()}', lambda: '†', lambda: 'ℝ', lambda: f'{n()}ⁿ',
        lambda: NOMBRES_EXT[int(rng.integers(len(NOMBRES_EXT)))], lambda: NOMBRES_EXT[int(rng.integers(len(NOMBRES_EXT)))],
    ]
    return plantillas[int(rng.integers(len(plantillas)))]()


def inyectar_simbolos(texto, rng):
    palabras = texto.split(' ')
    for _ in range(int(rng.integers(1, 3))):
        palabras.insert(int(rng.integers(len(palabras) + 1)), fragmento_simbolos(rng))
    return ' '.join(palabras)


# EE2: la s larga «ſ» de los libros antiguos. Se DIBUJA la ſ y la etiqueta sigue siendo «s» (EE1 leía la ſ como «f» en sueco,
# noruego, estonio y neerlandés). Regla de imprenta: ſ dentro de la palabra (seguida de otra letra), «s» redonda al final; nunca antes de f, b o k
# ni después de f. LIBRARIUS_S_LARGA = parte de las líneas en que se aplica (0 = como antes).
S_LARGA_PROB = float(os.environ.get('LIBRARIUS_S_LARGA', 0))


def con_s_larga(texto):
    letras = list(texto)
    for i, c in enumerate(letras):
        if c != 's' or i + 1 >= len(letras):
            continue
        siguiente, anterior = letras[i + 1], (letras[i - 1] if i else ' ')
        if siguiente.isalpha() and siguiente not in 'fbk' and anterior != 'f':
            letras[i] = 'ſ'
    return ''.join(letras)


# Letra gótica sintética: parte de las líneas en alemán, dibujadas con fuentes góticas libres (OFL) y s larga. Completa
# las líneas reales de preparar-lineas-fraktur.py.
GOTICO_PROB = float(os.environ.get('LIBRARIUS_GOTICO', 0))
# Idiomas que se dibujan en gótica. Phone E: sueco, danés, finés, estonio, letón y neerlandés, que también se imprimían así.
GOTICO_IDIOMAS = os.environ.get('LIBRARIUS_GOTICO_IDIOMAS', 'de').split(',')
FUENTES_GOTICAS = (('google-fonts/ofl/unifrakturmaguntia/UnifrakturMaguntia-Book.ttf', 0.6), ('google-fonts/ofl/unifrakturcook/UnifrakturCook-Bold.ttf', 0.2),
                   ('google-fonts/ofl/grenzegotisch/GrenzeGotisch[wght].ttf', 0.2))
# Las ligaduras de la gótica (ch, ck, tz y las de la ſ) tienen forma propia en los libros. PIL sin raqm no aplica GSUB: sin esto se dibujaban
# las letras sueltas y el lector entrenado perdía la «h» de «ch» en las páginas reales.
LIGADURAS = (('ſch', ('longs_c_h',)), ('ch', ('c_h',)), ('ck', ('c_k', 'ck')), ('tz', ('t_z',)), ('ſſ', ('longs_longs',)), ('ſi', ('longs_i',)),
             ('ſt', ('uniFB05',)), ('ſh', ('longs_h',)), ('ſl', ('longs_l',)))
_goticas = {}


def fuente_gotica(archivo):
    """(entrada de fuente, reemplazos): la fuente en memoria con cada glifo de ligadura en un código de uso privado."""
    if archivo not in _goticas:
        from fontTools.ttLib import TTFont
        t = TTFont(RAIZ_TIP / archivo)
        glifos, nuevos, reemplazos = set(t.getGlyphOrder()), {}, []
        for letras, nombres in LIGADURAS:
            nombre = next((n for n in nombres if n in glifos), None)
            if nombre:
                codigo = 0xE000 + len(nuevos)
                nuevos[codigo] = nombre
                reemplazos.append((letras, chr(codigo)))
        for tabla in t['cmap'].tables:
            if tabla.isUnicode():
                tabla.cmap.update(nuevos)
        salida = io.BytesIO()
        t.save(salida)
        _goticas[archivo] = ({'archivo': archivo, 'variable': archivo.endswith('].ttf'), 'datos': salida.getvalue(),
                              'signos': frozenset(chr(c) for c in t.getBestCmap()) - frozenset(simbolos.MALOS.get(archivo, '') if CORREGIDO else '')}, reemplazos)
    return _goticas[archivo]


def con_ligaduras(texto, reemplazos):
    for letras, codigo in reemplazos:
        texto = texto.replace(letras, codigo)
    return texto


FONDOS_PROB = float(os.environ.get('LIBRARIUS_FONDOS', 0))     # parte de las líneas con papel de color (0 = como E4: fondo claro y tinta oscura)


P_OSCURO = float(os.environ.get('LIBRARIUS_OSCURO', 0.20))
# E8: parte de las líneas con la letra sobre un recorte de FOTO (a veces aclarada, como un afiche).
# Fotos de objetos de Wikimedia Commons y Open Images (las de Custos, ya en los créditos de los modelos); las del Banco-libre quedan solo para medir.
FOTOS_PROB = float(os.environ.get('LIBRARIUS_FOTOS', 0))
DIR_FOTOS = Path(os.environ.get('LIBRARIUS_DIR_FOTOS', os.environ.get('FOTOS_OBJETOS', 'fotos-objetos')))
LISTA_FOTOS = Path(os.environ.get('FOTOS_LISTA', 'fotos-lista.json'))
_fotos = None


def fotos_fondo(rng, n=300, lado=640):
    """Pozo de fotos en gris (n fotos al azar, lado largo <= lado), cargado una vez por proceso."""
    global _fotos
    if _fotos is None:
        rutas = sorted(DIR_FOTOS.glob('*.jpg'))
        if LISTA_FOTOS.exists():                                      # FOTOS_LISTA: nombres de las fotos que entran
            permitidas = set(json.loads(LISTA_FOTOS.read_text(encoding='utf-8')))
            rutas = [r for r in rutas if r.name in permitidas]
        elegidas = [rutas[i] for i in np.random.default_rng(int(rng.integers(1 << 30))).choice(len(rutas), size=min(n, len(rutas)), replace=False)]
        _fotos = []
        for r in elegidas:
            im = cv2.imread(str(r), cv2.IMREAD_GRAYSCALE)
            if im is None or min(im.shape) < 64:
                continue
            f = lado / max(im.shape)
            _fotos.append(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im)
    return _fotos


def sobre_foto(a, fondo, tinta, rng):
    """La línea dibujada (fondo y tinta lisos) con la letra pasada a un recorte de foto del mismo tamaño. La letra es oscura o clara según el
    brillo de la foto debajo; a veces la foto se aclara hacia el blanco (afiche, portada) o se oscurece (letra blanca sobre foto)."""
    fotos = fotos_fondo(rng)
    if not fotos or tinta == fondo:
        return a
    h, w = a.shape
    foto = fotos[int(rng.integers(len(fotos)))]
    escala = max(h / foto.shape[0], w / foto.shape[1]) * rng.uniform(1.0, 2.5)
    foto = cv2.resize(foto, (max(w, int(foto.shape[1] * escala) + 1), max(h, int(foto.shape[0] * escala) + 1)), interpolation=cv2.INTER_LINEAR)
    y0, x0 = int(rng.integers(0, foto.shape[0] - h + 1)), int(rng.integers(0, foto.shape[1] - w + 1))
    f = foto[y0:y0 + h, x0:x0 + w].astype(np.float32)
    u = rng.random()
    if u < 0.35:
        f = f * (1 - (s := rng.uniform(0.3, 0.7))) + 255 * s       # aclarada
    elif u < 0.5:
        f = f * rng.uniform(0.35, 0.7)                                  # oscurecida
    alfa = np.clip((a.astype(np.float32) - fondo) / (tinta - fondo), 0, 1)
    letra = float(rng.integers(0, 50)) if f.mean() > 128 else float(rng.integers(205, 256))
    return np.clip(alfa * letra + (1 - alfa) * f, 0, 255).astype(np.uint8)
RECORTE_PROB = float(os.environ.get('LIBRARIUS_RECORTE', 0))   # E7: parte de las líneas recortadas como las recorta el sitio (0 = como E4 y E5)


def recorte_como_sitio(a, rng):
    """Recorta la línea de arriba a abajo como lo hace el lector del sitio: alrededor de la tinta, con un alto de 1,4 a 2,2 veces el de la
    tinta (Versus marca la banda de la línea y el lector toma 1,8 veces su alto). Así una línea TODA EN MAYÚSCULAS queda tan ajustada
    como en una página real; con el alto completo de la fuente, el modelo confundía mayúsculas y minúsculas (en una factura)."""
    borde = np.concatenate([a[:2].ravel(), a[-2:].ravel(), a[:, :2].ravel(), a[:, -2:].ravel()])
    fondo = int(np.median(borde))
    filas = np.flatnonzero((np.abs(a.astype(np.int16) - fondo) > 40).any(axis=1))
    if len(filas) < 3:
        return a
    y0, y1 = int(filas[0]), int(filas[-1]) + 1
    alto = max(4, int(round((y1 - y0) * rng.uniform(1.4, 2.2))))
    centro = (y0 + y1) / 2 + rng.uniform(-0.08, 0.08) * (y1 - y0)
    arriba = int(round(centro - alto / 2))
    pad_arriba, pad_abajo = max(0, -arriba), max(0, arriba + alto - a.shape[0])
    if pad_arriba or pad_abajo:
        a = np.pad(a, ((pad_arriba, pad_abajo), (0, 0)), constant_values=fondo)
        arriba += pad_arriba
    return a[arriba:arriba + alto]     # parte de las líneas de color con fondo oscuro y letra clara (0,20 = como E5)


# Ronda EO11p: los textos japoneses son literatura y casi no traen números (244 cifras de ancho completo en 9,5 millones de caracteres), y el lector escribía
# «1» donde dice «１». Parte de las líneas japonesas que llevan una fecha, un artículo, una cantidad o una numeración, tres de cada cuatro en ancho completo. 0 = apagado; el banco no lo usa.
CIFRAS_JA = 0.0 if simbolos.BANCO else float(os.environ.get('LIBRARIUS_CIFRAS_JA', 0))
_ANCHAS = str.maketrans('0123456789,.%()', '０１２３４５６７８９，．％（）')


def con_cifras_japonesas(texto, rng):
    n = lambda a, b: str(int(rng.integers(a, b)))
    formas = [lambda: f"{('明治', '大正', '昭和', '平成', '令和')[int(rng.integers(5))]}{n(1, 64)}年{n(1, 13)}月{n(1, 32)}日", lambda: f'{n(1900, 2030)}年', lambda: f'{n(1, 13)}月{n(1, 32)}日',
              lambda: f'第{n(1, 200)}条', lambda: f'第{n(1, 100)}条第{n(1, 10)}項', lambda: f'({n(1, 30)})', lambda: f'{n(1, 1000)},{int(rng.integers(1000)):03d}円', lambda: f'{n(1, 500)}万円',
              lambda: f'{n(1, 100)}.{n(0, 10)}%', lambda: f'{n(1, 400)}名', lambda: f'{n(1, 100)}歳', lambda: f'{n(1, 25)}時{n(0, 60)}分', lambda: f'{n(1, 40)}頁', lambda: f'{n(1, 30)} ']
    for _ in range(int(rng.integers(1, 3))):
        forma = formas[int(rng.integers(len(formas)))]()
        if rng.random() < 0.75:
            forma = forma.translate(_ANCHAS).replace(' ', '\u3000' if '\u3000' in alfabeto.CARACTER_A_INDICE else ' ')
        k = int(rng.integers(len(texto) + 1)) if rng.random() < 0.7 else 0
        texto = texto[:k] + forma + texto[k:]
    return texto


def _gris(rgb):
    """Luminancia (la que ve el reconocedor, que trabaja en escala de grises)."""
    return int(round(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]))


def colores_papel(rng):
    """(fondo, tinta) en gris para una línea sobre papel de color, calculados desde colores RGB.
    Por defecto 55 % papel claro teñido (crema, amarillento, pastel), 25 % papel de color medio (saturado), 20 % fondo oscuro con letra clara (E5).
    LIBRARIUS_OSCURO (0 a 1) cambia la parte de fondo oscuro; las otras dos se reparten el resto en la misma proporción 55:25. Con 0 (E6) el
    reconocedor no ve letra clara sobre oscuro: el lector del sitio invierte esas líneas una por una (letraClaraLinea)."""
    u = rng.random()
    if u < (1 - P_OSCURO) * 0.55 / 0.80:
        base = rng.integers(140, 256, 3)
        base[int(rng.integers(3))] = int(rng.integers(215, 256))              # un canal alto: sigue siendo un papel claro
        papel = base
        tinta = rng.integers(0, 90, 3)
    elif u < 1 - P_OSCURO:
        papel = np.array(cv2.cvtColor(np.uint8([[[rng.integers(0, 180), rng.integers(90, 230), rng.integers(120, 230)]]]), cv2.COLOR_HSV2RGB)[0, 0], int)
        tinta = rng.integers(0, 60, 3)
    else:
        papel = rng.integers(0, 80, 3)
        tinta = rng.integers(170, 256, 3)
    fondo, t = _gris(papel), _gris(tinta)
    if abs(fondo - t) < 70:                                                   # contraste mínimo para que la línea se pueda leer
        t = 0 if fondo >= 128 else 255
    return fondo, t


class Generador:
    def __init__(self, pozo, tipografias=None, cobertura=None, prob_cobertura=0.0):
        self.pozo = pozo
        self.cobertura, self.prob_cobertura = cobertura, prob_cobertura      # cadenas de cobertura (generador/cobertura.py); solo en el entrenamiento, nunca en la validación
        self.tip = tipografias or Tipografias()
        self.fondos = FONDOS_PROB
        idiomas = [i for i in PESOS_IDIOMA if i in pozo.idiomas]
        p = np.array([PESOS_IDIOMA[i] for i in idiomas])
        self.idiomas, self.p_idioma = idiomas, p / p.sum()

    def texto(self, idioma, rng, largo):
        """Como _texto_base; con EE2, en el 60 % de los casos reintenta hasta que la línea traiga una letra con signo elegida entre las del idioma.
        Con cobertura, una parte de las líneas son cadenas donde cada carácter y cada par se ven con el mismo peso."""
        if self.cobertura is not None and self.prob_cobertura > 0 and self.cobertura.disponible(idioma) and rng.random() < self.prob_cobertura:
            return self.cobertura.cadena(idioma, rng, largo)
        if not EN_EE2 or idioma not in ESPECIALES or rng.random() >= PROB_ESPECIAL:
            return self._texto_base(idioma, rng, largo)
        objetivo = ESPECIALES[idioma][int(rng.integers(len(ESPECIALES[idioma])))]
        for _ in range(14):
            texto = self._texto_base(idioma, rng, largo)
            if objetivo in texto:
                return texto
        return texto

    def _texto_base(self, idioma, rng, largo):
        t = self._texto_pozo(idioma, rng, largo)
        return con_cifras_japonesas(t, rng) if CIFRAS_JA and idioma == 'ja' and rng.random() < CIFRAS_JA else t

    def _texto_pozo(self, idioma, rng, largo):
        """Una línea (o varias unidas) recortada en límite de palabra a un largo entre largo[0] y largo[1]."""
        minimo, maximo = largo
        texto = self.pozo.linea(idioma, rng)
        while len(texto) < minimo:
            texto += ' ' + self.pozo.linea(idioma, rng)
        if len(texto) > maximo:
            palabras = texto.split(' ')
            inicio = int(rng.integers(len(palabras)))
            salida = ''
            for palabra in palabras[inicio:]:
                if len(salida) + len(palabra) + (1 if salida else 0) > maximo:
                    break
                salida = (salida + ' ' + palabra) if salida else palabra
            texto = salida if len(salida) >= min(minimo, 3) else texto[:maximo].strip()
        return texto

    def _partes_versalitas(self, texto, f_grande, f_chica, inicial_grande):
        """Lista (carácter, fuente) para dibujar el texto en versalitas: letras en mayúscula pequeña, con la inicial grande si se pide."""
        partes, inicio_palabra = [], True
        if CORREGIDO:                                                 # como Office: la mayúscula, grande; la minúscula, mayúscula pequeña
            return [(ch.upper() if len(ch.upper()) == 1 else ch, f_chica if ch.islower() else f_grande) for ch in texto]
        for ch in texto:
            if ch == ' ':
                inicio_palabra = True
                partes.append((ch, f_grande))
                continue
            grande = (not ch.isalpha()) or (inicial_grande and inicio_palabra)
            partes.append((ch, f_grande if grande else f_chica))
            inicio_palabra = False
        return partes

    def renderizar(self, texto, rng, versalitas=False, vecino=None, gotica=False, recorte=False):
        # V6: una línea con símbolos se dibuja con una fuente que los traiga todos o, como en un documento real, con la del texto y otra
        # de respaldo para los signos que le faltan
        mezcla = alfabeto.CON_SIMBOLOS_V6 and bool(set(texto) & (simbolos.NUEVOS | simbolos.ESCASOS))
        entrada = None if mezcla and rng.random() < 0.5 else self.tip.elegir_para(rng, texto)
        if entrada is None and mezcla:
            entrada = self.tip.elegir_para(rng, ''.join(c for c in texto if c not in simbolos.NUEVOS and c not in simbolos.ESCASOS))
        else:
            mezcla = False
        if gotica:
            u, acumulado = rng.random(), 0.0
            for archivo, peso in FUENTES_GOTICAS:
                acumulado += peso
                if u <= acumulado:
                    break
            (entrada, reemplazos), mezcla = fuente_gotica(archivo), False
            if CORREGIDO and not set(texto) <= entrada['signos']:       # la gótica no trae ese signo (½, €, α…): dibujaría el cuadro de «no existe»
                return None
            texto = con_ligaduras(texto, reemplazos)
        if entrada is None:
            return None
        tam = int(rng.integers(18, 72))
        f = self.tip.fuente(entrada, tam, rng)
        try:
            asc, desc = f.getmetrics()
            partes = None
            if mezcla and not versalitas:
                partes, usadas, juntos = [], {}, {}
                if simbolos.RESPALDO_JUNTOS and rng.random() < simbolos.RESPALDO_JUNTOS:
                    for ch in dict.fromkeys(texto):
                        if (ch in simbolos.NUEVOS or ch in simbolos.ESCASOS) and ch not in juntos and not self.tip.soporta(entrada, ch):
                            archivo = simbolos.respaldo(ch, rng)
                            if archivo is not None:
                                for x in {ch} | (simbolos.parecidos_de(ch, archivo) & set(texto)):
                                    juntos.setdefault(x, archivo)
                for ch in texto:
                    fuente = f
                    if ch in juntos:
                        archivo = juntos[ch]
                        fuente = usadas.get(archivo)
                        if fuente is None:
                            fuente = usadas[archivo] = self.tip.fuente({'archivo': archivo, 'variable': simbolos.RESPALDO_VARIADO and simbolos.es_variable(archivo)}, tam, rng)
                    elif (ch in simbolos.NUEVOS or ch in simbolos.ESCASOS) and not self.tip.soporta(entrada, ch):
                        archivo = simbolos.respaldo(ch, rng)
                        if archivo is None:
                            return None
                        fuente = usadas.get(archivo)             # un solo grosor por línea: la fuente en caché es el mismo objeto
                        if fuente is None:
                            fuente = usadas[archivo] = self.tip.fuente({'archivo': archivo, 'variable': simbolos.RESPALDO_VARIADO and simbolos.es_variable(archivo)}, tam, rng)
                    partes.append((ch, fuente))
                ancho = int(sum(fuente.getlength(ch) for ch, fuente in partes))
                izq = 0
            elif versalitas:
                chica = self.tip.fuente(entrada, max(8, int(tam * rng.uniform(0.74, 0.84))), rng)
                partes = self._partes_versalitas(texto, f, chica, inicial_grande=rng.random() < 0.6)
                ancho = int(sum(fuente.getlength(ch) for ch, fuente in partes))
                izq = 0
            else:
                izq, _, der, _ = f.getbbox(texto)
                ancho = der - min(izq, 0)
        except Exception:
            return None
        if ancho <= 4 or ancho > 3200:
            return None
        px = int(rng.integers(2, max(4, int(tam * 0.9))))
        pt, pb = int(tam * rng.uniform(0, 0.5)), int(tam * rng.uniform(0, 0.5))
        if self.fondos > 0 and rng.random() < self.fondos:
            fondo, tinta = colores_papel(rng)
        else:
            fondo, tinta = int(rng.integers(200, 256)), int(rng.integers(0, 90))
        alto = asc + desc + pt + pb
        img = Image.new('L', (ancho + 2 * px, alto), fondo)
        dibujo = ImageDraw.Draw(img)
        if partes is not None:
            x, base = px, pt + asc
            for ch, fuente in partes:
                dibujo.text((x, base), ch, font=fuente, fill=tinta, anchor='ls')
                x += fuente.getlength(ch)
        else:
            dibujo.text((px - min(izq, 0), pt), texto, font=f, fill=tinta)
        if vecino and (pt > 2 or pb > 2) and rng.random() < 0.5:           # restos de la línea de arriba o de abajo, como en un recorte real
            try:
                if pt > 2 and rng.random() < 0.6:
                    dibujo.text((px + int(rng.integers(0, 40)), pt - int(rng.uniform(0.55, 0.9) * (asc + desc))), vecino, font=f, fill=tinta)
                if pb > 2 and rng.random() < 0.6:
                    dibujo.text((px + int(rng.integers(0, 40)), pt + asc + desc - int(rng.uniform(0.1, 0.45) * (asc + desc))), vecino, font=f, fill=tinta)
            except Exception:
                pass
        a = np.asarray(img)
        tinta_px = (a < (fondo + tinta) // 2) if tinta < fondo else (a > (fondo + tinta) // 2)     # letra clara sobre fondo oscuro: la tinta es lo que supera el umbral
        if not tinta_px.any():
            return None
        if rng.random() < 0.4:                                        # recorte ajustado a la tinta
            filas = np.flatnonzero(tinta_px.any(axis=1))
            margen = int(rng.integers(0, 5))
            a = a[max(0, filas[0] - margen):filas[-1] + margen + 1]
        if recorte:                                                   # antes de la foto: sobre una foto todo parece tinta y salía la foto con dos franjas
            a = recorte_como_sitio(a, rng)
        if FOTOS_PROB > 0 and rng.random() < FOTOS_PROB:
            a = sobre_foto(a, fondo, tinta, rng)
        return a

    def lote(self, n, rng, largo=(20, 60), degradar_imagen=True, extras=True):
        """extras=False deja el texto tal cual (la validación), sin símbolos, mayúsculas ni versalitas."""
        imagenes, textos, idiomas = [], [], []
        intentos = 0
        while len(imagenes) < n and intentos < n * 20:
            intentos += 1
            goticos = [i for i in GOTICO_IDIOMAS if i in self.idiomas]
            gotica = extras and GOTICO_PROB > 0 and bool(goticos) and rng.random() < GOTICO_PROB
            idioma = (goticos[0] if len(goticos) == 1 else goticos[int(rng.integers(len(goticos)))]) if gotica else self.idiomas[rng.choice(len(self.idiomas), p=self.p_idioma)]
            texto = self.texto(idioma, rng, largo)
            versalitas = False
            if extras and not gotica and alfabeto.CON_SIMBOLOS_V6 and rng.random() < simbolos.PROB:
                texto = simbolos.linea(lambda: self.pozo.linea(idioma, rng), rng)
            elif extras and not gotica:
                u = rng.random()
                if u < 0.04:                                          # versalitas: la etiqueta es en mayúsculas
                    versalitas = True
                    if not CORREGIDO or not any(c.isupper() for c in texto):      # corregido: «Confucius» en versalitas se lee «Confucius»
                        texto = texto.upper()
                elif u < 0.14:                                        # todo en mayúsculas
                    texto = texto.upper()
                elif u < 0.24:                                        # con griegas, matemáticas o apellidos raros
                    texto = inyectar_simbolos(texto, rng)
            texto = alfabeto.limpiar_linea(texto)
            if not texto or len(texto) > 160:
                continue
            vecino = self.texto(idioma, rng, (15, 60)) if (extras and rng.random() < 0.3) else None
            if vecino is not None:
                vecino = alfabeto.limpiar_linea(vecino)
            dibujo = texto
            if CORREGIDO:
                texto = texto.replace('ſ', 's')                       # los textos que ya traen ſ (portugués antiguo): se dibuja y se lee «s», como en todo lo demás
            if gotica or (S_LARGA_PROB > 0 and extras and not versalitas and rng.random() < S_LARGA_PROB):
                dibujo = con_s_larga(texto)                           # se dibuja la ſ; la etiqueta queda con «s»
            if gotica:
                vecino = None
            recorte = CORREGIDO and RECORTE_PROB > 0 and rng.random() < RECORTE_PROB
            a = self.renderizar(dibujo, rng, versalitas=versalitas, vecino=vecino, gotica=gotica, recorte=recorte)
            if a is None and gotica and CORREGIDO:                    # se cambia el texto (sin signos raros) y sigue siendo gótica: no baja su parte
                texto = (alfabeto.limpiar_linea(self._texto_base(idioma, rng, largo)) or '').replace('ſ', 's')
                a = self.renderizar(con_s_larga(texto), rng, gotica=True, recorte=recorte) if texto and len(texto) <= 160 else None
            if a is None:
                continue
            if not CORREGIDO and RECORTE_PROB > 0 and rng.random() < RECORTE_PROB:
                a = recorte_como_sitio(a, rng)
            if degradar_imagen:
                a = degradar(a, rng)
            a = a_alto_fijo(a)
            if a.shape[1] > ANCHO_MAX:
                continue
            # Sin tinta visible no hay nada que leer: una imagen casi lisa con etiqueta enseñaría a inventar texto.
            if np.percentile(a, 60) - np.percentile(a, 1) < 45:
                continue
            imagenes.append(a)
            textos.append(texto)
            idiomas.append(idioma)
        return imagenes, textos, idiomas
