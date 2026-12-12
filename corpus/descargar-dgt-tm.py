r"""DGT-TM (memoria de traducción de la Comisión Europea): texto en 21 idiomas para dibujar líneas de entrenamiento de Librarius.

Licencia: Decisión 2011/833/UE (reutilización de documentos de la Comisión, uso comercial permitido con crédito). Revisión legal 2026-12-10
(revisión legal del autor). Crédito: «© Unión Europea, DGT-TM (Comisión Europea, Centro Común de Investigación),
https://joint-research-centre.ec.europa.eu/language-technology-resources/dgt-translation-memory_es; fecha de la última actualización de cada volumen; la Comisión conserva la propiedad».
Condiciones: se omiten los actos de normas internacionales de contabilidad (IAS/IFRS) y los acuerdos internacionales (CELEX sector 2).
Uso: py descargar-dgt-tm.py Vol_2020_1 [Vol_2019_1 ...]   (baja el zip de wt-public.emm4u.eu si no está, extrae y escribe textos + manifiesto-dgt-tm.jsonl)"""
import json, re, sys, time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import Manifiesto, particion, descargar  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
CARPETA = DESTINO / 'dgt-tm'
IDIOMAS = ('es', 'en', 'fr', 'de', 'it', 'pt', 'nl', 'sv', 'da', 'fi', 'pl', 'cs', 'sk', 'hu', 'ro', 'hr', 'sl', 'lt', 'lv', 'et', 'bg')
URL = 'https://wt-public.emm4u.eu/Resources/{rel}/{vol}.zip'
LANG = '{http://www.w3.org/XML/1998/namespace}lang'
IFRS = re.compile(r'International (Financial Reporting|Accounting) Standard|IFRS|IAS \d', re.I)
FECHA_PAGINA = '2021-11-15'      # última actualización que muestra la página del JRC (consultada 2026-12-10)


def volumenes_url(vol):
    anio = int(vol.split('_')[1])
    return URL.format(rel=f'DGT-TM-{anio + 1}', vol=vol)


def procesar(zip_ruta, vol, man):
    z = zipfile.ZipFile(zip_ruta)
    salida = {}                                         # (idioma, particion) -> segmentos
    docs = omitidos_ifrs = omitidos_ac = 0
    for nombre in z.namelist():
        if not nombre.endswith('.tmx'):
            continue
        celex = nombre[:-4]
        if celex[:1] == '2':                            # acuerdos internacionales
            omitidos_ac += 1
            continue
        segs = {i: [] for i in IDIOMAS}
        ifrs = False
        for _, tu in ET.iterparse(z.open(nombre), events=('end',)):
            if tu.tag != 'tu':
                continue
            for tuv in tu.iter('tuv'):
                lang = (tuv.get(LANG) or '')[:2].lower()
                seg = tuv.find('seg')
                if lang in segs and seg is not None and seg.text:
                    texto = ' '.join(seg.text.split())
                    segs[lang].append(texto)
                    if lang == 'en' and IFRS.search(texto):
                        ifrs = True
            tu.clear()
        if ifrs:
            omitidos_ifrs += 1
            continue
        docs += 1
        p = particion(celex)
        for lang, lista in segs.items():
            salida.setdefault((lang, p), []).extend(lista)
    n = 0
    for (lang, p), lista in sorted(salida.items()):
        vistos, unicos = set(), []
        for s in lista:
            if len(s) >= 6 and s not in vistos:
                vistos.add(s); unicos.append(s)
        ruta = CARPETA / 'textos' / lang / f'{vol}-{p}.txt'
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text('\n'.join(unicos) + '\n', encoding='utf-8', newline='\n')
        id_ = f'dgt-tm:{vol}:{lang}:{p}'
        if not man.tiene(id_):
            man.agregar({'id': id_, 'fuente': 'DGT-TM', 'url': volumenes_url(vol), 'idioma': lang, 'titulo': f'DGT-TM {vol} ({lang})',
                         'autores': 'Comisión Europea', 'licencia': 'https://eur-lex.europa.eu/eli/dec/2011/833/oj', 'estado': 'ok',
                         'ruta': ruta.relative_to(DESTINO).as_posix(), 'caracteres': sum(map(len, unicos)),
                         'dominio_publico_cr': 'no', 'base_legal': 'Decisión 2011/833/UE; revisión legal 2026-12-10', 'particion': p,
                         'fecha': time.strftime('%Y-%m-%d'), 'actualizacion_pagina': FECHA_PAGINA})
        n += 1
    print(f'{vol}: {docs} documentos, {omitidos_ifrs} IAS/IFRS y {omitidos_ac} acuerdos omitidos, {n} archivos de texto', flush=True)


def main():
    man = Manifiesto(DESTINO, 'manifiesto-dgt-tm.jsonl')
    for vol in sys.argv[1:]:
        zip_ruta = CARPETA / f'{vol}.zip'
        if not zip_ruta.exists():
            zip_ruta.write_bytes(descargar(volumenes_url(vol), timeout=600))
        procesar(zip_ruta, vol, man)


if __name__ == '__main__':
    main()
