"""Descarga libros de Project Gutenberg para el corpus de Librarius (etapa 1).

Uso:
  py descargar-gutenberg.py --listar                 cuántos libros elegiría por idioma y género, sin descargar
  py descargar-gutenberg.py                          descarga (se puede cortar y retomar: salta lo ya hecho)
  py descargar-gutenberg.py --max-por-idioma 50 --idiomas es,pt

- Catálogo oficial: https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz
- Los libros salen de dos servidores oficiales a la vez (ver SERVIDORES), un hilo por servidor y una pausa de 2 s
  entre pedidos a cada uno (--espera), que es lo que pide su política de robots. Sin rsync (no está en esta PC).
- Se quita el encabezado y el pie de Gutenberg: llevan su marca registrada y no son parte del libro.
- Base legal (regla del plan, 2026-11-12): descarga legal; los textos son de dominio público en EE. UU. Para cada libro
  se anota si además lo es en Costa Rica (todas las personas de la ficha muertas en 1955 o antes; Ley 6683, art. 58).
- Selección por idioma mezclando géneros: ronda entre las categorías de Gutenberg ("Category: ...") en orden al azar
  fijo (semilla), así un tope por idioma no se llena con un solo género.
"""
import argparse
import csv
import gzip
import queue
import random
import re
import sys
import threading
import time
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

URL_CATALOGO = 'https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz'
# Servidores oficiales de la lista MIRRORS.ALL de Gutenberg que sirven /cache/epub/. aleph.pglaf.org se probó el
# 2026-11-12 y tardaba 8,5 s por libro (contra 0,8 s del sitio principal), así que no se usa.
SERVIDORES = ['https://www.gutenberg.org', 'https://gutenberg.pglaf.org']
DIAS_CATALOGO = 30
TAMANIO_MINIMO = 3000  # caracteres de texto útil; menos que eso no es un libro (índices, fichas)

INICIO = re.compile(r'^\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG E-?BOOK.*$', re.I | re.M)
FIN = re.compile(r'^\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG E-?BOOK.*$', re.I | re.M)
ROL = re.compile(r'\[[^\]]*\]')
SIGLO = re.compile(r'(\d{1,2})(st|nd|rd|th) century', re.I)
ANIOS = re.compile(r'(\d{1,4})?\??\s*(BCE)?\s*-\s*(?:approximately\s*)?(\d{1,4})?\??\s*(BCE)?\s*$')


def anio_muerte(persona):
    """Año de muerte de una persona de la ficha: int, -1 si es antigua (a. C.), 'vivo' si solo hay nacimiento,
    o None si no se sabe."""
    texto = ROL.sub('', persona).strip().rstrip(',').strip()
    if 'BCE' in texto:
        return -1
    siglo = SIGLO.search(texto)
    if siglo:
        return int(siglo.group(1)) * 100
    m = ANIOS.search(texto)
    if not m:
        return None
    if m.group(3):
        return int(m.group(3))
    if m.group(1):
        return 'vivo'
    return None


def dominio_publico_cr(autores):
    if not autores.strip():
        return 'desconocido', None
    muertes = [anio_muerte(p) for p in autores.split(';') if p.strip()]
    if any(m == 'vivo' for m in muertes):
        return 'no', None
    conocidas = [m for m in muertes if isinstance(m, int)]
    maximo = max(conocidas) if conocidas else None
    if maximo is not None and maximo > comun.ULTIMO_ANIO_MUERTE_LIBRE:
        return 'no', maximo
    if len(conocidas) < len(muertes):
        return 'desconocido', maximo
    return 'si', maximo


def obtener_catalogo(destino):
    ruta = destino / 'fuentes' / 'gutenberg' / 'pg_catalog.csv.gz'
    if not ruta.exists() or time.time() - ruta.stat().st_mtime > DIAS_CATALOGO * 86400:
        datos = comun.descargar(URL_CATALOGO)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(datos)
    with gzip.open(ruta, 'rt', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def categorias(fila):
    return [b.split(':', 1)[1].strip() for b in fila['Bookshelves'].split(';') if b.strip().startswith('Category:')]


def elegir(filas, idiomas, maximo, semilla):
    """{idioma: [fila, ...]} mezclando géneros."""
    por_idioma = defaultdict(lambda: defaultdict(list))
    for fila in filas:
        if fila['Type'] != 'Text':
            continue
        langs = [x.strip() for x in fila['Language'].split(';')]
        idioma = next((x for x in langs if x in idiomas), None)
        if not idioma:
            continue
        cats = categorias(fila) or ['(sin categoría)']
        por_idioma[idioma][cats[0]].append(fila)
    azar = random.Random(semilla)
    elegidos = {}
    for idioma, grupos in por_idioma.items():
        colas = []
        for nombre in sorted(grupos):
            lista = grupos[nombre][:]
            azar.shuffle(lista)
            colas.append(lista)
        azar.shuffle(colas)
        salida = []
        while colas and (maximo is None or len(salida) < maximo):
            for cola in colas:
                if cola and (maximo is None or len(salida) < maximo):
                    salida.append(cola.pop())
            colas = [c for c in colas if c]
        elegidos[idioma] = salida
    return elegidos


def limpiar(texto):
    texto = texto.replace('\r\n', '\n').replace('\r', '\n').lstrip('﻿')
    inicio, fin = INICIO.search(texto), FIN.search(texto)
    if not inicio or not fin or fin.start() <= inicio.end():
        return None
    return texto[inicio.end():fin.start()].strip('\n') + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=comun.DESTINO_POR_DEFECTO)
    p.add_argument('--idiomas', default=','.join(comun.IDIOMAS))
    p.add_argument('--max-por-idioma', type=int, default=2000, help='0 = todos')
    p.add_argument('--espera', type=float, default=2.0, help='segundos entre pedidos a CADA servidor')
    p.add_argument('--servidores', nargs='+', default=SERVIDORES,
                   help='servidores oficiales con /cache/epub/; uno por hilo, cada uno con su pausa')
    p.add_argument('--semilla', type=int, default=20261112)
    p.add_argument('--listar', action='store_true')
    a = p.parse_args()
    idiomas = [x.strip() for x in a.idiomas.split(',') if x.strip()]
    maximo = a.max_por_idioma or None

    filas = obtener_catalogo(a.destino)
    elegidos = elegir(filas, idiomas, maximo, a.semilla)

    if a.listar:
        for idioma in idiomas:
            lista = elegidos.get(idioma, [])
            cr = Counter(dominio_publico_cr(f['Authors'])[0] for f in lista)
            gen = Counter((categorias(f) or ['(sin categoría)'])[0] for f in lista)
            print(f'{idioma}: {len(lista)} libros; dominio público en CR: {dict(cr)}')
            print('   géneros:', ', '.join(f'{k} {v}' for k, v in gen.most_common(8)))
        return

    manifiesto = comun.Manifiesto(a.destino)
    pendientes = [(i, f) for i in idiomas for f in elegidos.get(i, []) if not manifiesto.tiene('gutenberg:' + f['Text#'])]
    print(f'Pendientes: {len(pendientes)} (ya hechos: {len(manifiesto.ids)}); servidores: {", ".join(a.servidores)}',
          flush=True)
    cola = queue.Queue()
    for item in pendientes:
        cola.put(item)
    candado = threading.Lock()
    cuenta = Counter()
    parar = threading.Event()

    def trabajador(servidor):
        # Un hilo por servidor: cada servidor recibe un pedido cada --espera segundos, como pide su política.
        while not parar.is_set():
            try:
                idioma, fila = cola.get_nowait()
            except queue.Empty:
                return
            try:
                procesar(servidor, idioma, fila)
            except Exception as e:  # red caída: cortar todo y retomar después, sin marcar el libro
                print(f'  Error de red en {fila["Text#"]} ({servidor}): {e}. Se corta; volver a correr para seguir.',
                      flush=True)
                parar.set()
                return
            time.sleep(a.espera)

    def procesar(servidor, idioma, fila):
        num = fila['Text#']
        url = f'{servidor}/cache/epub/{num}/pg{num}.txt'
        registro = {'id': 'gutenberg:' + num, 'fuente': 'Project Gutenberg', 'url': url, 'idioma': idioma,
                    'titulo': fila['Title'], 'autores': fila['Authors']}
        # Un servidor que no tiene el libro (404) o que lo rechaza (p. ej. 406, visto con el libro 40 en
        # www.gutenberg.org) no frena nada: se prueba con los demás y, si ninguno lo da, el libro queda omitido.
        datos, error_http = None, None
        for destino_servidor in [servidor] + [s for s in a.servidores if s != servidor]:
            url = f'{destino_servidor}/cache/epub/{num}/pg{num}.txt'
            registro['url'] = url
            try:
                datos = comun.descargar(url)
            except urllib.error.HTTPError as e:
                datos, error_http = None, e.code
            if datos is not None:
                break
            time.sleep(a.espera)
        texto = None
        motivo = (f'HTTP {error_http} en todos los servidores' if error_http else 'no está en ningún servidor') if datos is None else None
        if datos is not None:
            crudo = datos.decode('utf-8', errors='replace')
            if crudo.count('�') > len(crudo) / 1000:
                motivo = 'codificación rota'
            else:
                texto = limpiar(crudo)
                if texto is None:
                    motivo = 'sin marcas de inicio y fin de Gutenberg'
                elif len(texto) < TAMANIO_MINIMO:
                    motivo, texto = 'demasiado corto', None
        if texto is None:
            registro.update(estado='omitido', motivo=motivo)
            ok_o_omitido = 'omitidos'
        else:
            dp, muerte = dominio_publico_cr(fila['Authors'])
            relativa = Path('textos') / 'gutenberg' / idioma / f'{num}.txt'
            sha = comun.guardar_texto(a.destino / relativa, texto)
            registro.update(
                estado='ok', ruta=relativa.as_posix(), caracteres=len(texto), sha256=sha,
                idiomas_ficha=fila['Language'], categorias=categorias(fila), temas=fila['Subjects'],
                anio_muerte_max=muerte, dominio_publico_cr=dp,
                base_legal='Descarga legal de Project Gutenberg (dominio público en EE. UU.)',
                particion=comun.particion(f"{fila['Authors']}|{fila['Title']}"),
                fecha=time.strftime('%Y-%m-%d'))
            ok_o_omitido = 'ok'
        with candado:
            manifiesto.agregar(registro)
            cuenta[ok_o_omitido] += 1
            cuenta['hechos'] += 1
            cuenta[servidor] += 1
            if cuenta['hechos'] % 100 == 0:
                por_servidor = ', '.join(f'{s.split("//")[1]} {cuenta[s]}' for s in a.servidores)
                print(f'  {cuenta["hechos"]}/{len(pendientes)}  bien {cuenta["ok"]}  omitidos {cuenta["omitidos"]}'
                      f'  ({por_servidor})  {time.strftime("%H:%M")}', flush=True)

    hilos = [threading.Thread(target=trabajador, args=(s,)) for s in a.servidores]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    print(f'Listo: bien {cuenta["ok"]}, omitidos {cuenta["omitidos"]}.', flush=True)


if __name__ == '__main__':
    main()
