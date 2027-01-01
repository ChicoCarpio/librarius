"""Entrena el reconocedor de líneas de Librarius Phone (experimentos E1, E2…) con líneas generadas al vuelo.

Uso:  py entrenar.py --nombre E1 --pasos 60000
      py entrenar.py --nombre E1 --pasos 60000 --reanudar        (sigue desde el último punto guardado)

- Datos: generador/lineas.py sobre los pozos de líneas de entrenamiento, y con --mezcla-pdf una parte de líneas REALES de PDF
  (pool_pdf.py, preparadas con preparar-lineas-pdf.py) con defectos de escáner al vuelo. Cada lote es nuevo.
- Cada lote tiene un largo de texto parecido entre sus líneas (así el relleno de ancho es poco).
- Validación: líneas de otros libros, dibujadas (con y sin defectos, CER por idioma) y, si hay pozo de PDF, reales de PDF de otros libros.
- Salida: entrenamientos/<nombre>/ (mejor.pt, ultimo.pt, registro.jsonl).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader, IterableDataset

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI / 'generador'))
import alfabeto  # noqa: E402
import lineas  # noqa: E402
import pozos  # noqa: E402
from pool_pdf import PoolPDF  # noqa: E402
from cobertura import Cobertura  # noqa: E402
from modelo import crear_modelo, parametros  # noqa: E402
import metadatos_modelo  # noqa: E402


def a_lote(imagenes, textos):
    """Listas -> tensores: imágenes con relleno (ancho múltiplo de 4), anchos, etiquetas planas y sus largos."""
    ancho = max(a.shape[1] for a in imagenes)
    ancho += (-ancho) % 4
    x = np.empty((len(imagenes), 1, lineas.ALTO, ancho), np.uint8)
    anchos = []
    for i, a in enumerate(imagenes):
        relleno = int(np.median(np.concatenate([a[:, :2].ravel(), a[:, -2:].ravel()])))
        x[i, 0, :, :a.shape[1]] = a
        x[i, 0, :, a.shape[1]:] = relleno
        anchos.append(a.shape[1])
    etiquetas = [alfabeto.codificar(t) for t in textos]
    return (torch.from_numpy(x), torch.tensor(anchos), torch.tensor([i for e in etiquetas for i in e]),
            torch.tensor([len(e) for e in etiquetas]))


PRESUPUESTO_PX = 70000   # líneas × ancho en píxeles por lote (128 líneas de ~550 px)
CJK = alfabeto.FAMILIA == 'eo1'                         # EO1 (chino, japonés, coreano): líneas de menos caracteres, cada uno casi tan ancho como el alto de la línea
ESCALA_LARGO = 0.4 if CJK else 1.0
PX_POR_CARACTER = 0.95 * lineas.ALTO if CJK else 11
if CJK:
    PRESUPUESTO_PX = int(PRESUPUESTO_PX * 24 / lineas.ALTO)      # la memoria sube con el alto: menos ancho por lote cuando la entrada es más alta


def linea_real(pool, rng, centro, degradar_imagen):
    """Una línea real de PDF lista para el lote: (imagen a 32 px de alto, texto) o None si no sirve."""
    a, texto = pool.muestra(rng, centro)
    if degradar_imagen:
        a = lineas.degradar(a, rng)
    a = lineas.a_alto_fijo(a)
    if a.shape[1] > lineas.ANCHO_MAX or np.percentile(a, 60) - np.percentile(a, 1) < 45:
        return None
    return a, texto


DESTINO_GOTICO = Path(os.environ.get('LIBRARIUS_LINEAS_GOTICO', os.environ.get('LIBRARIUS_DATOS', 'datos') + '/lineas-fraktur'))    # líneas reales en letra gótica (preparar-lineas-fraktur.py)


DESTINO_RU_ANTIGUO = Path(os.environ.get('LIBRARIUS_RU_ANTIGUO') or os.environ.get('LIBRARIUS_DATOS', 'datos') + '/extra/pozo-ru-antiguo')    # líneas reales de ruso antiguo (extra/alinear-paginas.py y extra/armar-pozo-ru-antiguo.py)


class LotesInfinitos(IterableDataset):
    def __init__(self, lote, semilla, mezcla_pdf=0.0, mezcla_gotico=0.0, mezcla_ru_antiguo=0.0, mezcla_cobertura=0.0, alfa_cobertura=0.8):
        self.mezcla_cobertura, self.alfa_cobertura = mezcla_cobertura, alfa_cobertura
        self.lote, self.semilla, self.mezcla_pdf, self.mezcla_gotico = lote, semilla, mezcla_pdf, mezcla_gotico
        self.mezcla_ru_antiguo = mezcla_ru_antiguo

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.semilla, info.id if info else 0])
        cobertura = Cobertura(alfa=self.alfa_cobertura) if self.mezcla_cobertura > 0 else None
        generador = lineas.Generador(pozos.Pozo('entrenamiento'), cobertura=cobertura, prob_cobertura=self.mezcla_cobertura)
        pool = PoolPDF('entrenamiento') if self.mezcla_pdf > 0 else None
        pool_g = PoolPDF('entrenamiento', DESTINO_GOTICO) if self.mezcla_gotico > 0 else None
        pool_ru = PoolPDF('entrenamiento', DESTINO_RU_ANTIGUO) if self.mezcla_ru_antiguo > 0 else None
        while True:
            u = rng.random()
            largo = (20, 90) if u < 0.7 else (3, 20)                       # largos de línea típicos y cortos
            largo = (largo[0] * ESCALA_LARGO, largo[1] * ESCALA_LARGO)
            centro = rng.uniform(*largo)
            # Presupuesto de memoria: líneas largas = menos líneas por lote (ancho × cantidad casi constante).
            n = int(np.clip(PRESUPUESTO_PX / (centro * PX_POR_CARACTER), 24, self.lote))
            n_real = int(round(n * self.mezcla_pdf)) if pool is not None and pool.disponible else 0
            n_got = int(round(n * self.mezcla_gotico)) if pool_g is not None and pool_g.disponible else 0
            n_ru = int(round(n * self.mezcla_ru_antiguo)) if pool_ru is not None and pool_ru.disponible else 0
            imagenes, textos, _ = generador.lote(n - n_real - n_got - n_ru, rng, largo=(max(2, int(centro * 0.75)), int(centro * 1.25) + 1))
            for _ in range(n_got * 3):
                if n_got <= 0:
                    break
                r = linea_real(pool_g, rng, centro, degradar_imagen=rng.random() < 0.85)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
                    n_got -= 1
            for _ in range(n_ru * 3):
                if n_ru <= 0:
                    break
                r = linea_real(pool_ru, rng, centro, degradar_imagen=rng.random() < 0.85)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
                    n_ru -= 1
            for _ in range(n_real * 3):
                if n_real <= 0:
                    break
                r = linea_real(pool, rng, centro, degradar_imagen=rng.random() < 0.85)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
                    n_real -= 1
            while len(imagenes) > 8 and len(imagenes) * max(a.shape[1] for a in imagenes) > 1.5 * PRESUPUESTO_PX:
                k = int(np.argmax([a.shape[1] for a in imagenes]))         # se saca la línea más ancha
                del imagenes[k], textos[k]
            yield a_lote(imagenes, textos)


def preparar_validacion(por_idioma=100, lineas_pdf=600):
    """{'sucio'|'limpio'|'simbolos'|'pdf_limpio'|'pdf_sucio': {grupo: (imágenes, textos)}} con semilla fija: siempre las mismas líneas de otros libros.
    sucio y limpio son iguales a los de E1 (comparables); simbolos lleva griegas, matemáticas, versalitas y mayúsculas; pdf_* son reales."""
    conjuntos = {}
    for nombre, degradar, extras, fondos in (('sucio', True, False, 0.0), ('limpio', False, False, 0.0), ('simbolos', True, True, 0.0)) + \
            ((('color', True, False, 1.0),) if lineas.FONDOS_PROB > 0 else ()):       # 'color' (papel de color y fondo oscuro) solo si el entrenamiento los usa; los demás conjuntos, sin color, siguen siendo comparables con E4
        rng = np.random.default_rng(777)
        conjunto = {}
        for idioma in pozos.IDIOMAS:
            pozo = pozos.Pozo('validacion', idiomas=(idioma,))
            if not pozo.idiomas:
                continue
            generador_val = lineas.Generador(pozo)
            generador_val.fondos = fondos
            imagenes, textos, _ = generador_val.lote(por_idioma, rng, largo=(int(15 * ESCALA_LARGO), int(70 * ESCALA_LARGO)), degradar_imagen=degradar, extras=extras)
            conjunto[idioma] = (imagenes, textos)
        conjuntos[nombre] = conjunto
    if alfabeto.CON_SIMBOLOS_V6:                       # 'v6': líneas con los símbolos nuevos (frases y reglas, con otros libros)
        rng = np.random.default_rng(781)
        conjunto = {}
        for idioma in pozos.IDIOMAS:
            pozo = pozos.Pozo('validacion', idiomas=(idioma,))
            if not pozo.idiomas:
                continue
            g = lineas.Generador(pozo)
            imagenes, textos = [], []
            while len(imagenes) < 60:
                t = alfabeto.limpiar_linea(lineas.simbolos.linea(lambda: pozo.linea(idioma, rng), rng))
                a = g.renderizar(t, rng) if t and len(t) <= 100 else None
                if a is None or a.shape[0] < 4:
                    continue
                a = lineas.a_alto_fijo(lineas.degradar(a, rng))
                if a.shape[1] <= lineas.ANCHO_MAX:
                    imagenes.append(a)
                    textos.append(t)
            conjunto[idioma] = (imagenes, textos)
        conjuntos['v6'] = conjunto
    pool = PoolPDF('validacion')
    if not CJK and pool.disponible and len(pool):          # EO1 no usa las líneas reales latinas (otra altura y otro alfabeto)
        for nombre, degradar in (('pdf_limpio', False), ('pdf_sucio', True)):
            rng = np.random.default_rng(778)
            imagenes, textos = [], []
            while len(imagenes) < lineas_pdf:
                r = linea_real(pool, rng, None, degradar)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
            conjuntos[nombre] = {'pdf': (imagenes, textos)}
    pool_g = PoolPDF('validacion', DESTINO_GOTICO)
    if not CJK and pool_g.disponible and len(pool_g):
        for nombre, degradar in (('gotico_limpio', False), ('gotico_sucio', True)):
            rng = np.random.default_rng(779)
            imagenes, textos = [], []
            while len(imagenes) < lineas_pdf:
                r = linea_real(pool_g, rng, None, degradar)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
            conjuntos[nombre] = {'gotico': (imagenes, textos)}
    pool_ru = PoolPDF('validacion', DESTINO_RU_ANTIGUO) if alfabeto.FAMILIA in ('ec1', 'dee') and not alfabeto.CON_SIMBOLOS_V6 else None      # solo con alfabeto cirílico
    if pool_ru is not None and pool_ru.disponible and len(pool_ru):
        for nombre, degradar in (('ruant_limpio', False), ('ruant_sucio', True)):
            rng = np.random.default_rng(780)
            imagenes, textos = [], []
            while len(imagenes) < lineas_pdf:
                r = linea_real(pool_ru, rng, None, degradar)
                if r is not None:
                    imagenes.append(r[0])
                    textos.append(r[1])
            conjuntos[nombre] = {'ru-antiguo': (imagenes, textos)}
    return conjuntos


@torch.no_grad()
def evaluar(modelo, conjunto, dispositivo):
    modelo.eval()
    resultado, errores_total, letras_total = {}, 0, 0
    for idioma, (imagenes, textos) in conjunto.items():
        errores = letras = 0
        for i in range(0, len(imagenes), 50):
            x, anchos, _, _ = a_lote(imagenes[i:i + 50], textos[i:i + 50])
            logits = modelo(x.to(dispositivo).float() / 255.0)
            mejores = logits.argmax(-1).cpu().numpy()
            for k, secuencia in enumerate(mejores):
                lectura = alfabeto.decodificar_ctc(secuencia[:int(anchos[k]) // 4 + 1])
                real = textos[i + k]
                errores += Levenshtein.distance(lectura, real)
                letras += len(real)
        resultado[idioma] = errores / max(1, letras)
        errores_total += errores
        letras_total += letras
    modelo.train()
    return errores_total / max(1, letras_total), resultado


def pesos_por_letra(viejos, alfabeto_viejo, propios):
    """Pesos para arrancar con otro alfabeto: cada letra hereda la salida de ESA letra en el modelo de origen (y el vacío, la suya); las que el origen no
    conoce empiezan al azar."""
    if list(alfabeto_viejo) == list(alfabeto.ALFABETO):
        return viejos
    fila = {c: i + 1 for i, c in enumerate(alfabeto_viejo)}
    comunes = [(i + 1, fila[c]) for i, c in enumerate(alfabeto.ALFABETO) if c in fila]
    a_donde, de_donde = [0] + [x for x, _ in comunes], [0] + [y for _, y in comunes]
    pesos = dict(viejos)
    for nombre in ('salida.weight', 'salida.bias'):
        nuevo = propios[nombre].clone()
        nuevo[a_donde] = viejos[nombre][de_donde].to(nuevo.device)
        pesos[nombre] = nuevo
    print(f'salida: {len(comunes)} letras heredadas de {len(alfabeto_viejo)}; {len(alfabeto.ALFABETO) - len(comunes)} nuevas al azar', flush=True)
    return pesos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--nombre', default='E1')
    p.add_argument('--pasos', type=int, default=60000)
    p.add_argument('--lote', type=int, default=128)
    p.add_argument('--procesos', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--cada', type=int, default=2000, help='pasos entre validaciones')
    p.add_argument('--reanudar', action='store_true')
    p.add_argument('--semilla', type=int, default=1234)
    p.add_argument('--mezcla-pdf', type=float, default=0.0, help='parte de cada lote con líneas reales de PDF (0 = como E1)')
    p.add_argument('--arquitectura', choices=('base', 'phone', 'media'), default='base', help='media = prueba de capacidad (24 px, canales de E3, una BiLSTM de 224); base = E1 a E3 (32 px); phone = E4 (24 px, ~2,5 veces menos cálculo; hay que correr con LIBRARIUS_ALTO=24)')
    p.add_argument('--mezcla-gotico', type=float, default=0.0, help='parte de cada lote con líneas reales en letra gótica (OCR-D-GT-VD-SBB)')
    p.add_argument('--mezcla-cobertura', type=float, default=0.0, help='parte de las líneas de texto que son cadenas de cobertura (cada carácter y cada par con el mismo peso); hace falta extra/armar-cobertura.py')
    p.add_argument('--alfa-cobertura', type=float, default=0.8, help='0 = peso igual para todos; 1 = peso inverso a la frecuencia')
    p.add_argument('--mezcla-ru-antiguo', type=float, default=0.0, help='parte de cada lote con líneas reales de ruso anterior a 1918 (nevmenandr; pozo-ru-antiguo)')
    p.add_argument('--inicio', default='', help='partir de los pesos de otro entrenamiento (p. ej. E2); el optimizador y el programa empiezan de cero')
    p.add_argument('--precision', choices=('bf16', 'fp32'), default='bf16',
                   help='bf16 = como E1 a EO1; fp32 = fp32 con TF32: en la RTX 3500 Ada del satélite el bf16 es 2,4 veces más lento (7,4 contra 18,2 pasos/s con lotes hechos)')
    a = p.parse_args()
    if a.mezcla_ru_antiguo > 0 and alfabeto.CON_SIMBOLOS_V6 and not (os.environ.get('LIBRARIUS_RU_ANTIGUO') and (DESTINO_RU_ANTIGUO / 'obras.json').exists()):
        raise SystemExit('ruso antiguo: falta LIBRARIUS_RU_ANTIGUO con la carpeta del pozo y su obras.json')
    if a.precision == 'fp32':
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    salida = AQUI / 'entrenamientos' / a.nombre
    salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device('cuda')
    if os.environ.get('LIBRARIUS_TOPE_VRAM'):      # con 8.596 clases la caché de PyTorch llena los 12 GB, Windows pasa a la RAM y va 4 veces más lento; con tope, la libera. No cambia el cálculo
        torch.cuda.set_per_process_memory_fraction(float(os.environ['LIBRARIUS_TOPE_VRAM']))
    modelo = crear_modelo(a.arquitectura, alto=lineas.ALTO).to(dispositivo)
    assert modelo.alto == lineas.ALTO, f'la arquitectura {a.arquitectura} usa alto {modelo.alto}: correr con LIBRARIUS_ALTO={modelo.alto} (ahora {lineas.ALTO})'
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=1e-2)
    programa = torch.optim.lr_scheduler.OneCycleLR(optimizador, max_lr=a.lr, total_steps=a.pasos, pct_start=0.05)
    paso, mejor = 0, 1e9
    if a.inicio:
        origen = torch.load(AQUI / 'entrenamientos' / a.inicio / 'mejor.pt', map_location=dispositivo)
        pesos = pesos_por_letra(origen['modelo'], origen['alfabeto'], modelo.state_dict())
        modelo.load_state_dict(pesos)
        print(f'Pesos iniciales de {a.inicio}', flush=True)
    if a.reanudar and (salida / 'ultimo.pt').exists():
        punto = torch.load(salida / 'ultimo.pt', map_location=dispositivo)
        modelo.load_state_dict(punto['modelo'])
        optimizador.load_state_dict(punto['optimizador'])
        programa.load_state_dict(punto['programa'])
        paso, mejor = punto['paso'], punto['mejor']
        print(f'Reanudado en el paso {paso}', flush=True)
    print(f'{parametros(modelo):,} parámetros, {alfabeto.N_CLASES} clases; {a.pasos} pasos de {a.lote} líneas; mezcla de PDF reales {a.mezcla_pdf:.0%}', flush=True)

    validacion = preparar_validacion()
    cargador = DataLoader(LotesInfinitos(a.lote, a.semilla + paso, a.mezcla_pdf, a.mezcla_gotico, a.mezcla_ru_antiguo, a.mezcla_cobertura, a.alfa_cobertura), batch_size=None, num_workers=a.procesos,
                          prefetch_factor=6, persistent_workers=True, pin_memory=True)
    modelo.train()
    t0, perdida_media, n_media = time.time(), 0.0, 0
    registro = open(salida / 'registro.jsonl', 'a', encoding='utf-8')
    for x, anchos, etiquetas, largos in cargador:
        if paso >= a.pasos:
            break
        x = x.to(dispositivo, non_blocking=True).float() / 255.0
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.precision == 'bf16'):
            logits = modelo(x)
        logprob = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)     # T, B, C
        entradas = torch.clamp(anchos // 4, max=logprob.shape[0])
        perdida = F.ctc_loss(logprob, etiquetas, entradas, largos, blank=0, reduction='mean', zero_infinity=True)
        optimizador.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        optimizador.step()
        programa.step()
        paso += 1
        perdida_media += float(perdida.detach())
        n_media += 1
        if paso % 200 == 0:
            print(f'paso {paso}  pérdida {perdida_media / n_media:.3f}  lr {programa.get_last_lr()[0]:.2e}  '
                  f'{paso / max(1, time.time() - t0) :.1f} pasos/s  {time.strftime("%H:%M")}', flush=True)
            perdida_media, n_media = 0.0, 0
        if paso % a.cada == 0 or paso == a.pasos:
            resultados = {nombre: evaluar(modelo, conjunto, dispositivo) for nombre, conjunto in validacion.items()}
            cer = {nombre: r[0] for nombre, r in resultados.items()}
            cer_sucio, por_idioma = resultados['sucio']
            print(f'  >> paso {paso}: ' + ', '.join(f'{k} {v:.2%}' for k, v in cer.items()) + '  |  ' +
                  ', '.join(f'{k} {v:.1%}' for k, v in por_idioma.items()), flush=True)
            registro.write(json.dumps({'paso': paso, 'cer': cer, 'por_idioma': por_idioma, 'hora': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
            registro.flush()
            claves = ('sucio',) if alfabeto.FAMILIA == 'eo1' else ('sucio', 'ruant_sucio') if alfabeto.FAMILIA == 'ec1' else ('sucio', 'pdf_sucio', 'gotico_sucio', 'ruant_sucio')      # EC1 no lee los PDF ni las góticas (son de idiomas latinos)
            if alfabeto.CON_SIMBOLOS_V6:
                claves += ('v6',)
            criterio = float(np.mean([cer[k] for k in claves if k in cer]))      # el mejor punto: promedio de dibujadas sucias, PDF reales sucios, góticas sucias y ruso antiguo sucio
            punto = {'modelo': modelo.state_dict(), 'optimizador': optimizador.state_dict(),
                     'programa': programa.state_dict(), 'paso': paso, 'mejor': mejor, 'alfabeto': alfabeto.ALFABETO, 'arquitectura': a.arquitectura, 'alto': lineas.ALTO,
                     'meta': metadatos_modelo.meta('librarius', a.nombre, lineas.ALTO, con_alfabeto=False, clases=alfabeto.N_CLASES)}
            if criterio < mejor:
                mejor = punto['mejor'] = criterio
                torch.save({'modelo': modelo.state_dict(), 'paso': paso, 'criterio': criterio, 'cer': cer, 'alfabeto': alfabeto.ALFABETO, 'arquitectura': a.arquitectura, 'alto': lineas.ALTO, 'meta': punto['meta']}, salida / 'mejor.pt')
            torch.save(punto, salida / 'ultimo.pt')
    print('Terminado.', flush=True)


if __name__ == '__main__':
    main()
