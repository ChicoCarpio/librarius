# Librarius

**Librarius** (latín: copista, el que trabaja con libros) lee las líneas de texto de una página: es el lector del reconocimiento de texto (OCR) de [Mini Cookies](https://www.minicookies.net). Trabaja con los otros modelos propios del sitio: **Versus** encuentra las líneas de la página, **Librarius** las lee y **Dispositor** arma la estructura. Todo corre en el navegador: la página no sale de la computadora. Cómo funciona y cómo elegir los idiomas: [guía de Librarius](https://www.minicookies.net/guias/librarius-lector-de-texto).

## Versiones en el sitio
| Versión | Idiomas |
|---|---|
| **Librarius Phone V5** | Español, inglés, portugués, francés, alemán e italiano, con signos de formularios y monedas (₡, casillas, viñetas, fracciones…) |
| **Librarius Phone E V3** | Neerlandés, sueco, danés, noruego, finés, polaco, checo, eslovaco, húngaro, rumano, turco, catalán, croata, esloveno, lituano, letón y estonio |
| **Librarius Phone C V2** | Ruso (también anterior a 1918), ucraniano, bielorruso, búlgaro, serbio y macedonio |
| **Librarius Phone O V3** | Chino simplificado, japonés y coreano |

Archivos de los modelos publicados (cada uno lleva los datos de autor y la licencia dentro, en `metadata_props`; solo se pueden usar dentro de las herramientas de minicookies.net):

| Versión | Archivo | SHA-256 |
|---|---|---|
| Librarius Phone V5 | [`modelo/librarius-phone-v5-int8.onnx`](modelo/librarius-phone-v5-int8.onnx) (2,7 MB) | `63e4000964b9e839bd24d7e365c9b5caa8a22741618cd2e7f17ac16e8abb3994` |
| Librarius Phone E V3 | [`modelo/librarius-phone-e-v3-int8.onnx`](modelo/librarius-phone-e-v3-int8.onnx) (2,7 MB) | `9cdc8803bbb4b2a2ce1ade788915b338e14723f245f68f3e2c54a8cec5ea1186` |
| Librarius Phone O V3 | [`modelo/librarius-phone-o-v3-int8.onnx`](modelo/librarius-phone-o-v3-int8.onnx) (5,0 MB) | `e5631985eaf664927cd25ce2475edfa5d6221bf6c3b582477d73578c46ddc355` |

Phone C V2 no está en el repositorio: se usa desde las herramientas del sitio.

## Cómo es
- **Arquitectura:** red CRNN entrenada desde cero, sin pesos de terceros: una CNN, capas LSTM bidireccionales y pérdida CTC. La versión Phone tiene unos 1,1 millones de parámetros y lee líneas de 24 píxeles de alto (32 en la versión oriental).
- **Datos:** líneas dibujadas al vuelo con texto de obras de dominio público o con licencia abierta y tipografías de Google Fonts (OFL y Apache), con defectos simulados (desenfoque, ruido, JPEG, papel de color, letra clara sobre fondo oscuro, texto sobre fotos), más líneas reales recortadas de PDF digitales con su texto exacto y líneas de letra gótica de **GT4HistOCR** (CC BY 4.0). Las obras se eligen con un filtro de licencias (`ia/licencias.py`) y se parten por obra entre entrenamiento, validación y prueba.
- Phone V5, Phone E V3 y Phone O V3 se entrenan sin texto ni PDF con licencia CC BY-SA o GFDL: el filtro de `ia/licencias.py` los deja fuera. Phone C V2 todavía arrastra material con esas licencias (Wikipedia y Wikisource), que figura en los [créditos del sitio](https://www.minicookies.net/creditos); se reemplaza cuando una versión sin él la iguale.
- Los libros, las líneas y las tipografías no se publican en este repositorio.

## Resultados
Tasa de error por carácter (cuanto menor, mejor) del OCR del sitio, en páginas escaneadas reales de Wikisource:
- **Librarius Phone V5 con Versus Phone V3** (300 páginas en idiomas latinos): 4,23 % (la versión anterior, Phone V4: 4,22 %: empate en texto); mejora en condiciones difíciles: texto sobre una foto, de 13,87 % a 13,07 %, y texto dentro de una caja, de 3,01 % a 2,57 %.
- **Por familia (con Versus Phone V3):** Phone E V3, 5,07 % en 402 páginas; Phone O V3, 4,18 % en 42; Phone C V2, 8,32 % en 111.

## Qué hay aquí
- `ia/modelo.py` (la red), `ia/alfabeto.py` (los signos de cada familia), `ia/entrenar.py` (el entrenamiento) y `ia/generador/` (las líneas sintéticas, los pozos de texto y el índice de tipografías).
- `ia/preparar-lineas*.py`, `ia/pdf_lineas.py` y `ia/pool_pdf.py`: líneas reales de PDF digitales y de letra gótica. `ia/extra/`: alfabeto y tipografías de los idiomas orientales, ruso antiguo y texto sintético.
- `corpus/`: los descargadores del corpus y `comun.py` (manifiesto con la licencia de cada obra y partición por obra).
- `ia/metadatos_modelo.py`: versión reducida del módulo que guarda los datos del autor dentro de cada modelo.
- Las rutas de los datos se leen de variables de entorno (`LIBRARIUS_DATOS` y otras). Los nombres E, EE, EC y EO del código son los de los entrenamientos internos; las versiones publicadas llevan nombre con V.

Atribución de GT4HistOCR: Springmann, Reul, Dipper y Baiter (2018), «Ground Truth for training OCR engines on historical documents in German Fraktur and Early Modern Latin», *Journal for Language Technology and Computational Linguistics* 33(1), 97-114. Datos: [Zenodo 1344132](https://zenodo.org/records/1344132), licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Librarius** reads the text lines of a page: it is the reader of Mini Cookies' text recognition (OCR), together with **Versus** (finds the lines) and **Dispositor** (page structure). It runs fully inside the browser.

- Versions on the site: Librarius Phone V5 (Spanish, English, Portuguese, French, German, Italian), Phone E V3 (17 more Latin-script languages), Phone C V2 (Cyrillic) and Phone O V3 (Simplified Chinese, Japanese, Korean). The files of Phone V5, Phone E V3 and Phone O V3 are in `modelo/` (name, size and SHA-256 in the Spanish section above); Phone C V2 is not in the repository.
- Phone V5, Phone E V3 and Phone O V3 are trained without CC BY-SA or GFDL text and PDFs: the filter in `ia/licencias.py` leaves them out. Phone C V2 still carries material under those licenses (Wikipedia and Wikisource), listed in the [site credits](https://www.minicookies.net/en/creditos); it is replaced once a version without it matches it.
- CRNN (CNN + bidirectional LSTM + CTC) trained from scratch, about 1.1 M parameters; trained on rendered lines from public-domain or openly licensed text and real lines from digital PDFs.
- Character error rate (with Versus Phone V3): V5 4.23 % on 300 Latin-script pages (previous version, V4: 4.22 %); E V3 5.07 % on 402 pages; O V3 4.18 % on 42; C V2 8.32 % on 111.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
