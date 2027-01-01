"""Líneas con los símbolos de V6 : frases del modelo local, reglas de uso sobre texto real y líneas de parecidos.

Las frases son de Gemma 4 12B; las reglas colocan cada símbolo donde va en un documento, con texto de los pozos.
Además: fuentes de respaldo para los signos que la tipografía principal no trae (así salen en los documentos) y las familias apartadas
para el banco de medida (una de cada diez; el entrenamiento nunca las usa).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

import alfabeto

AQUI = Path(__file__).resolve().parent
RAIZ_TIP = Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/tipografias')
DIR_FRASES = Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/simbolos')
LISTA = json.loads((AQUI.parent / 'simbolos' / 'lista.json').read_text(encoding='utf-8'))['grupos']
NUEVOS = set(alfabeto.SIGNOS_V6)
FAMILIA_FRASES = {'e7': 'lat', 'ee1': 'este', 'ec1': 'cir', 'eo1': 'ori'}.get(alfabeto.FAMILIA, 'lat')
PROB = float(os.environ.get('LIBRARIUS_SIMBOLOS', 0.22))          # parte de las líneas que llevan símbolos
BANCO = os.environ.get('LIBRARIUS_BANCO_SIMBOLOS', '') == '1'     # 1 = dibujar solo con las familias apartadas (medida)
# pares y grupos que se confunden: se ven juntos en la misma línea
PARECIDOS = ['cçć⊂⊃⊄⊆∈∉€¢©', 'x×✗', '-–—‑=≡', 'o°º0○', 'vV∨√▽▼', 'AΔ∆▲△', 'uU∪n∩', 'sS$§', 'LŁ₤£', 'T₸₮†', 'RP₽℗®', 'N№₦', 'KkK₭', 'W₩', 'p₱þ₧',
             '≤<≦≲', '≥>≧≳', '=≅≃≈≉≢≠', '|‖1lI', '.·•⋅', '!‼⁉‽?', '%‰‱', '^↑⇑', '→⇒↗↪', '0Ø∅⊘θ', '+⊕±⁺₊', '*※⊗', '()⁽⁾₍₎']

# Refuerzo: parte de las elecciones va a los grupos y parejas más difíciles. No toca el banco (no usa linea()).
FOCO = float(os.environ.get('LIBRARIUS_SIMBOLOS_FOCO', 0))
FLOJOS = [c for g in ('sub_super', 'fracciones', 'monedas') for c in LISTA.get(g, '') if c in NUEVOS]
DUROS = ['xX×✗', '+⊕±⁺₊4', 'uU∪n∩', '→⇒↗', 'pPρ₱', '.·•⋅', '-–—‑⁻₋=₌', '()⁽⁾₍₎', 'º°⁰o0']

# Ronda T2: al reforzar «∪» se escribe también una «U» en la misma posición. Sin esto «∪43» sale 2,7 veces más que «U43» y el lector
# aprende la costumbre, no el dibujo. Apagado por defecto.
PAREJA_U = os.environ.get('LIBRARIUS_SIMBOLOS_PAREJA_U', '') == '1'
# Ronda EE9: parejas que el lector confunde (∅→Ø porque Ø es letra en da y no; ≉→≠, ≧→≥…). Parte de los insertados de «reglas» que llevan un
# signo de estas parejas Y su parecido en la misma forma, los dos por igual. 0 = apagado (para poder repetir las rondas anteriores).
PAREJAS = float(os.environ.get('LIBRARIUS_SIMBOLOS_PAREJAS', 0))
CONFUNDIDAS = [('∅', 'Ø'), ('≉', '≠'), ('≉', '≈'), ('≢', '≠'), ('≧', '≥'), ('≦', '≤'), ('≳', '≥'), ('≲', '≤'), ('‱', '‰'), ('≅', '≃'),
               ('₍₎', '()'), ('⁽⁾', '()'), ('₊', '+'), ('⁺', '+'), ('‽', '?'), ('₤', '£')]
CONFUNDIDAS = [(x, y) for x, y in CONFUNDIDAS if all(c in alfabeto.CARACTER_A_INDICE for c in x + y)]
# Ronda EO9: signos que ya estaban en el alfabeto y que menos de ESCASOS_MIN familias del índice dibujan (en el oriental, ✗ solo en 4 de 112 y con dos
# formas): también pueden tomar el dibujo de una fuente de respaldo. 0 = apagado. La lista se arma en lineas.Tipografias, por familias y no por fallos del banco.
ESCASOS_MIN = int(os.environ.get('LIBRARIUS_SIMBOLOS_ESCASOS', 0))
ESCASOS = set()
# Ronda EO10p: el 42 % de las fuentes de respaldo son de grosor variable y salían siempre con el de fábrica (en Source Sans 3 y Murecho, el más fino), y una
# familia con muchos archivos pesaba más que otra. Encendido: grosor al azar y todas las familias por igual. Apagado por defecto; el banco nunca lo usa.
RESPALDO_VARIADO = os.environ.get('LIBRARIUS_RESPALDO_VARIADO', '') == '1' and not BANCO
_variables, _por_familia = None, {}
# Ronda EO12p: el signo raro salía de la fuente de respaldo y sus parecidos de la principal; el lector no los comparaba en el mismo dibujo («✗» y «X», «¢» y «₵»).
# Parte de las líneas con respaldo en que los parecidos del signo se dibujan con esa misma fuente. 0 = apagado; el banco no lo usa.
RESPALDO_JUNTOS = 0.0 if BANCO else float(os.environ.get('LIBRARIUS_RESPALDO_JUNTOS', 0))
_cmaps = {}


def parecidos_de(c, archivo):
    """Los parecidos de c que esa fuente dibuja (y dibuja bien)."""
    if archivo not in _cmaps:
        try:
            f = TTFont(str(RAIZ_TIP / archivo), lazy=True, fontNumber=0)
            _cmaps[archivo] = frozenset(map(chr, f.getBestCmap() or {})) - frozenset(MALOS.get(archivo, ''))
            f.close()
        except Exception:
            _cmaps[archivo] = frozenset()
    return {x for g in PARECIDOS + DUROS if c in g for x in g if x != c} & _cmaps[archivo]


def es_variable(archivo):
    global _variables
    if _variables is None:
        _variables = {i['archivo'] for i in json.loads((RAIZ_TIP / 'indice.json').read_text(encoding='utf-8')) if str(i['variable']) == 'True'}
    return archivo in _variables
VIEJOS = '✗≠∪⇒'                                                  # ya estaban en el alfabeto y se confunden con los nuevos: se refuerzan
_ruta_malos = AQUI.parent / 'simbolos' / 'glifos-malos.json'      # dibujos equivocados; el banco no los filtra
MALOS = json.loads(_ruta_malos.read_text(encoding='utf-8')) if _ruta_malos.exists() and not BANCO else {}
# además, fuentes ilegibles, sin minúsculas y con signos en blanco o iguales a otro
FUENTES_MALAS = json.loads((AQUI / 'fuentes-malas.json').read_text(encoding='utf-8')) if not BANCO else {'ilegibles': [], 'sin_minusculas': [], 'signos': {}}
for _archivo, _signos in FUENTES_MALAS['signos'].items():
    MALOS[_archivo] = ''.join(sorted(set(MALOS.get(_archivo, '') + _signos)))


def familia_de(archivo):
    return archivo.split('/')[-2]


def apartada(archivo):
    return int(hashlib.md5(familia_de(archivo).encode()).hexdigest(), 16) % 10 == 0


def sirve(archivo):
    """¿Esta fuente entra en este uso? El entrenamiento deja fuera las apartadas; el banco usa solo esas."""
    return apartada(archivo) == BANCO


def armar_respaldo():
    """{símbolo: [archivos]} con todas las fuentes OFL y Apache que dibujan cada signo nuevo (se arma una vez)."""
    cuenta = {c: [] for c in NUEVOS}
    for licencia in ('ofl', 'apache'):
        for carpeta in sorted((RAIZ_TIP / 'google-fonts' / licencia).iterdir()):
            for ttf in sorted(carpeta.glob('*.ttf'))[:2]:
                try:
                    f = TTFont(str(ttf), lazy=True, fontNumber=0)
                    cmap = f.getBestCmap() or {}
                    f.close()
                except Exception:
                    continue
                for c in NUEVOS:
                    if ord(c) in cmap:
                        cuenta[c].append(str(ttf.relative_to(RAIZ_TIP)).replace('\\', '/'))
    (AQUI.parent / 'simbolos' / 'respaldo.json').write_text(json.dumps(cuenta, ensure_ascii=False), encoding='utf-8')
    return cuenta


_respaldo = None


def buscar_escasos(indice, obligatorios):
    """Llena ESCASOS con los signos viejos que dibujan menos de ESCASOS_MIN familias de `indice` y les arma su respaldo con el índice general."""
    global _respaldo
    if not ESCASOS_MIN or BANCO:
        return
    familias = {}
    for i in indice:
        for c in i.get('ext', ''):
            familias.setdefault(c, set()).add(familia_de(i['archivo']))
    general = [i for i in json.loads((RAIZ_TIP / 'indice.json').read_text(encoding='utf-8')) if sirve(i['archivo']) and i['archivo'] not in FUENTES_MALAS['ilegibles']]
    respaldo(next(iter(NUEVOS)), np.random.default_rng(0))             # carga la tabla de los nuevos
    for c in alfabeto.CARACTER_A_INDICE:
        if len(c) != 1 or c.isalnum() or c.isspace() or c in NUEVOS or c in obligatorios or len(familias.get(c, ())) >= ESCASOS_MIN:
            continue
        archivos = [i['archivo'] for i in general if c in i.get('ext', '') and c not in MALOS.get(i['archivo'], '')]
        if archivos:
            _respaldo[c] = archivos
            ESCASOS.add(c)


def respaldo(c, rng):
    """Una fuente que dibuje el signo c, o None."""
    global _respaldo
    if _respaldo is None:
        ruta = AQUI.parent / 'simbolos' / 'respaldo.json'
        _respaldo = json.loads(ruta.read_text(encoding='utf-8')) if ruta.exists() else armar_respaldo()
    todas = _respaldo.get(c) or []
    propias = [a for a in todas if sirve(a) and c not in MALOS.get(a, '')] or todas
    if RESPALDO_VARIADO and propias:
        if c not in _por_familia:
            grupos = {}
            for a in propias:
                grupos.setdefault(familia_de(a), []).append(a)
            _por_familia[c] = list(grupos.values())
        propias = _por_familia[c][int(rng.integers(len(_por_familia[c])))]
    return propias[int(rng.integers(len(propias)))] if propias else None


_frases = None


def frases():
    global _frases
    if _frases is None:
        conjunto = 'banco' if BANCO else 'entrenamiento'
        ruta = DIR_FRASES / f'frases-{conjunto}-{FAMILIA_FRASES}.jsonl'
        _frases = {}
        for linea in (open(ruta, encoding='utf-8') if ruta.exists() else ()):      # sin frases del modelo local quedan las reglas
            x = json.loads(linea)
            texto = alfabeto.limpiar_linea(x['texto'])
            if texto and x['s'] in texto:
                _frases.setdefault(x['s'], []).append(texto)
    return _frases


def uso(s, palabra, rng):
    """El símbolo s en una forma en que aparece en un documento. palabra() da una palabra del texto real del idioma."""
    n = lambda a=1, b=999: str(int(rng.integers(a, b)))
    monto = lambda: f'{n(1, 9999)},{int(rng.integers(100)):02d}' if rng.random() < 0.6 else f'{n(1, 999)}.{int(rng.integers(1000)):03d}'
    v = lambda: 'abcnxyzABCPQXY'[int(rng.integers(14))]
    grupo = next((g for g, x in LISTA.items() if s in x), '')
    if grupo == 'monedas':
        formas = [f'{s}{monto()}', f'{s} {monto()}', f'{monto()} {s}', f'{monto()}{s}', f'{palabra()}: {s} {monto()}', f'({s})']
    elif grupo == 'matematicas':
        if s in '∛∜∄∅∎ℙ∬∭∮':
            formas = [f'{s}{n(2, 99)}', f'{s}{v()} = {n()}', f'{v()} = {s}', f'{s} {v()} dx', f'{s}({v()})', f'{v()}. {s}']
        else:
            formas = [f'{v()} {s} {v()}', f'{v()} {s} {n()}', f'{n()} {s} {n()}', f'{v()}{s}{v()}', f'{palabra()} {s} {palabra()}']
    elif grupo == 'fracciones':
        formas = [s, f'{n(1, 40)}{s}', f'{n(1, 40)} {s}', f'{s} {palabra()}', f'{n(1, 9)}{s} {palabra()}']
    elif grupo == 'sub_super':
        base = v() if rng.random() < 0.7 else palabra()[:4]
        formas = [f'{base}{s}', f'{base}{s} {palabra()}', f'{n(1, 99)}{s}', f'{base}{s} + {v()}']
        if s in '⁽⁾₍₎':
            par = ('⁽', '⁾') if s in '⁽⁾' else ('₍', '₎')
            formas = [f'{v()}{par[0]}{n(1, 9)}{par[1]}', f'{palabra()[:5]}{par[0]}{v()}{par[1]} = {n()}']
    elif grupo == 'flechas':
        formas = [f'{palabra()} {s} {palabra()}', f'{s} {palabra()}', f'{v()} {s} {v()}', f'{n()} {s} {n()}', f'{palabra()} {s}']
    elif grupo == 'puntuacion_legales':
        if s in '‼⁉‽':
            formas = [f'{palabra()}{s}', f'{palabra()} {palabra()}{s}']
        elif s in '‴‱':
            formas = [f'{v()}{s}', f'{n()} {s}', f'{n()}{s}']
        else:
            formas = [f'{palabra()}{s}', f'{s} {palabra()}', f'{palabra()} {s} {n()}', f'{v()} {s} {v()}']
    elif grupo == 'formas':
        formas = [f'{s} {palabra()}', f'{s} {n()} %', f'{palabra()} {s}', f'{s}{n(1, 13)}', s * int(rng.integers(1, 4))]
    else:
        formas = [f'{s} {palabra()}', f'{s} {n(100, 9999)} {n(100, 9999)}', f'{palabra()} {s}', f'{s}{palabra()}', f'({s})']
    return formas[int(rng.integers(len(formas)))]


def linea(texto_real, rng):
    """Una línea con símbolos. texto_real() devuelve una línea de texto real del idioma."""
    palabra = lambda: (lambda p: p[int(rng.integers(len(p)))])(texto_real().split(' ') or ['total'])
    nuevos = alfabeto.SIGNOS_V6
    u = rng.random()
    if u < 0.45:                                                     # frase escrita por el modelo local (cada símbolo por igual)
        pozo = frases()
        s = nuevos[int(rng.integers(len(nuevos)))] if rng.random() < 0.8 or not pozo else list(pozo)[int(rng.integers(len(pozo)))]
        if FOCO and rng.random() < FOCO:
            s = FLOJOS[int(rng.integers(len(FLOJOS)))]
        if pozo.get(s):
            return pozo[s][int(rng.integers(len(pozo[s])))]
        return uso(s, palabra, rng)
    if u < 0.82:                                                     # reglas sobre una línea real: uno o dos símbolos
        palabras = texto_real().split(' ')[:9]
        for _ in range(int(rng.integers(1, 3))):
            if PAREJAS and rng.random() < PAREJAS:
                x, y = CONFUNDIDAS[int(rng.integers(len(CONFUNDIDAS)))]
                forma = uso(x[int(rng.integers(len(x)))], palabra, rng)
                for f in (forma, forma.translate(str.maketrans(x, y))):
                    palabras.insert(int(rng.integers(len(palabras) + 1)), f)
                continue
            lista = FLOJOS if FOCO and rng.random() < FOCO else nuevos
            if FOCO and rng.random() < 0.12:
                s = VIEJOS[int(rng.integers(len(VIEJOS)))]
                forma = [f'{s} {palabra()}', f'{palabra()} {s} {palabra()}', f'{s}{int(rng.integers(100))}', f'{palabra()}{s}'][int(rng.integers(4))]
                palabras.insert(int(rng.integers(len(palabras) + 1)), forma)
                if PAREJA_U and s == '∪':
                    palabras.insert(int(rng.integers(len(palabras) + 1)), forma.replace('∪', 'U'))
                continue
            palabras.insert(int(rng.integers(len(palabras) + 1)), uso(lista[int(rng.integers(len(lista)))], palabra, rng))
        return ' '.join(palabras)
    grupos = DUROS if FOCO and rng.random() < FOCO else PARECIDOS
    grupo = grupos[int(rng.integers(len(grupos)))]                   # parecidos juntos
    grupo = [c for c in grupo if c == ' ' or c in alfabeto.CARACTER_A_INDICE]
    trozos = []
    for _ in range(int(rng.integers(3, 8))):
        c = grupo[int(rng.integers(len(grupo)))]
        trozos.append([c, palabra() + ' ' + c, c + str(int(rng.integers(100))), palabra()[:3] + c + palabra()[:3]][int(rng.integers(4))])
    return ' '.join(trozos)
