# Librarius

**Librarius** (latín: copista, el que trabaja con libros) lee las líneas de texto de una página: es el lector del reconocimiento de texto (OCR) de [Mini Cookies](https://www.minicookies.net). Trabaja con los otros modelos propios del sitio: **Versus** encuentra las líneas de la página, **Librarius** las lee y **Dispositor** arma la estructura. Todo corre en el navegador: la página no sale de la computadora. Cómo funciona y cómo elegir los idiomas: [guía de Librarius](https://www.minicookies.net/guias/librarius-lector-de-texto).

## Versiones en el sitio
| Versión | Idiomas |
|---|---|
| **Librarius Phone V4** | Español, inglés, portugués, francés, alemán e italiano, con signos de formularios y monedas (₡, casillas, viñetas, fracciones…) |
| **Librarius Phone E V2** | Neerlandés, sueco, danés, noruego, finés, polaco, checo, eslovaco, húngaro, rumano, turco, catalán, croata, esloveno, lituano, letón y estonio |
| **Librarius Phone C V2** | Ruso (también anterior a 1918), ucraniano, bielorruso, búlgaro, serbio y macedonio |
| **Librarius Phone O V2** | Chino simplificado, japonés y coreano |

Los archivos de los modelos no están en este repositorio por ahora; se usan desde las herramientas del sitio.

## Cómo es
- **Arquitectura:** red CRNN entrenada desde cero, sin pesos de terceros: una CNN, capas LSTM bidireccionales y pérdida CTC. La versión Phone tiene unos 1,1 millones de parámetros y lee líneas de 24 píxeles de alto (32 en la versión oriental).
- **Datos:** líneas dibujadas al vuelo con texto de obras de dominio público o con licencia abierta y tipografías de Google Fonts (OFL y Apache), con defectos simulados (desenfoque, ruido, JPEG, papel de color, letra clara sobre fondo oscuro, texto sobre fotos), más líneas reales recortadas de PDF digitales con su texto exacto y líneas de letra gótica de **GT4HistOCR** (CC BY 4.0). Las obras se eligen con un filtro de licencias (`ia/licencias.py`) y se parten por obra entre entrenamiento, validación y prueba.
- Los libros, las líneas y las tipografías no se publican en este repositorio.

## Resultados
Tasa de error por carácter (cuanto menor, mejor) del OCR del sitio, en páginas escaneadas reales de Wikisource:
- **Librarius Phone V4 con Versus Phone V3** (40 páginas): 5,76 % en las páginas originales (la versión anterior, 5,99 %); texto impreso sobre una foto, de 25,48 % a 15,65 %; una columna de letra clara sobre fondo oscuro, de 10,69 % a 6,37 %.
- **Por familia:** Phone E V2, 5,05 % en 402 páginas; Phone O V2, 4,33 % en 42; Phone C V2, 8,32 % en 111.

## Qué hay aquí
- `ia/modelo.py` (la red), `ia/alfabeto.py` (los signos de cada familia), `ia/entrenar.py` (el entrenamiento) y `ia/generador/` (las líneas sintéticas, los pozos de texto y el índice de tipografías).
- `ia/preparar-lineas*.py`, `ia/pdf_lineas.py` y `ia/pool_pdf.py`: líneas reales de PDF digitales y de letra gótica. `ia/extra/`: alfabeto y tipografías de los idiomas orientales, ruso antiguo y texto sintético.
- `corpus/`: los descargadores del corpus y `comun.py` (manifiesto con la licencia de cada obra y partición por obra).
- `ia/metadatos_modelo.py`: versión reducida del módulo que guarda los datos del autor dentro de cada modelo.
- Las rutas de los datos se leen de variables de entorno (`LIBRARIUS_DATOS` y otras). Los nombres E, EE, EC y EO del código son los de los entrenamientos internos; las versiones publicadas llevan nombre con V.

Atribución de GT4HistOCR: Springmann, Reul, Dipper y Baiter (2018), «Ground Truth for training OCR engines on historical documents in German Fraktur and Early Modern Latin», *Journal for Language Technology and Computational Linguistics* 33(1), 97-114.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.2](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Librarius** reads the text lines of a page: it is the reader of Mini Cookies' text recognition (OCR), together with **Versus** (finds the lines) and **Dispositor** (page structure). It runs fully inside the browser.

- Versions on the site: Librarius Phone V4 (Spanish, English, Portuguese, French, German, Italian), Phone E V2 (17 more Latin-script languages), Phone C V2 (Cyrillic) and Phone O V2 (Simplified Chinese, Japanese, Korean). The model files are not in this repository for now.
- CRNN (CNN + bidirectional LSTM + CTC) trained from scratch, about 1.1 M parameters; trained on rendered lines from public-domain or openly licensed text and real lines from digital PDFs.
- Character error rate on real scanned Wikisource pages: 5.76 % (V4 with Versus Phone V3, 40 pages); E V2 5.05 %, O V2 4.33 %, C V2 8.32 %.
- License: [Mini Cookies Source Code and Models License 1.2](LICENSE.md) (source-available).
