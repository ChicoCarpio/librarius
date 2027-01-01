# Librarius

**Librarius** (latín: copista, el que trabaja con libros) lee las líneas de texto de una página: es el lector del reconocimiento de texto (OCR) de [Mini Cookies](https://www.minicookies.net). Trabaja con los otros modelos propios del sitio: **Versus** encuentra las líneas de la página, **Librarius** las lee y **Dispositor** arma la estructura. Todo corre en el navegador: la página no sale de la computadora. Cómo funciona y cómo elegir los idiomas: [guía de Librarius](https://www.minicookies.net/guias/librarius-lector-de-texto).

## Versiones en el sitio
| Versión | Idiomas |
|---|---|
| **Librarius Phone V6** | Español, inglés, portugués, francés, alemán e italiano |
| **Librarius Phone E V4** | Neerlandés, sueco, danés, noruego, finés, polaco, checo, eslovaco, húngaro, rumano, turco, catalán, croata, esloveno, lituano, letón y estonio |
| **Librarius Phone C V3** | Ruso (también anterior a 1918), ucraniano, bielorruso, búlgaro, serbio y macedonio |
| **Librarius Phone O V4** | Chino simplificado, japonés y coreano |

Las cuatro leen signos de formularios, monedas (₡, €, ₺, ₪, ₴…), fracciones, superíndices y subíndices, flechas y símbolos de matemáticas.

Archivos de los modelos publicados (cada uno lleva los datos de autor y la licencia dentro, en `metadata_props`; solo se pueden usar dentro de las herramientas de minicookies.net):

| Versión | Archivo | SHA-256 |
|---|---|---|
| Librarius Phone V6 | [`modelo/librarius-phone-v6-int8.onnx`](modelo/librarius-phone-v6-int8.onnx) (2,7 MB) | `47d415e09c5a6c1b7227ef3d1affcc731219274ec14329bfc26eeac65ddff572` |
| Librarius Phone E V4 | [`modelo/librarius-phone-e-v4-int8.onnx`](modelo/librarius-phone-e-v4-int8.onnx) (2,8 MB) | `4ac569e1bdf3eaef946b41d42e6aaeeca7ef369181f1f63820c67ba37617acaa` |
| Librarius Phone C V3 | [`modelo/librarius-phone-c-v3-int8.onnx`](modelo/librarius-phone-c-v3-int8.onnx) (2,8 MB) | `201a81c0b1ca7556fafe9c3296a86b0c0776fa38116598cf8ce8b2edbcdca63b` |
| Librarius Phone O V4 | [`modelo/librarius-phone-o-v4-int8.onnx`](modelo/librarius-phone-o-v4-int8.onnx) (5,3 MB) | `097c2863615dd66139d51c8c9ff7b976ca5403f73788d3d711db8ba11b90db3c` |

## Cómo es
- **Arquitectura:** red CRNN con pesos propios: una CNN, capas LSTM bidireccionales y pérdida CTC. Phone V6 y Phone O V4 se entrenaron desde cero; Phone E V4 y Phone C V3 parten de los pesos de otro modelo propio entrenado desde cero. Tiene unos 1,2 millones de parámetros (3,8 millones en la versión oriental) y lee líneas de 32 píxeles de alto.
- **Datos:** líneas dibujadas al vuelo con tipografías de Google Fonts (OFL y Apache-2.0) y texto de obras de dominio público o con licencia abierta, más frases con símbolos escritas por Gemma 4 12B (Apache-2.0) en un equipo propio y fragmentos armados por programa. Llevan defectos simulados: desenfoque, ruido, JPEG, papel de color, letra clara sobre fondo oscuro, texto sobre fotos. Según la versión, se suman líneas reales: recortes de PDF digitales con su texto exacto, letra gótica de **OCR-D-GT-VD-SBB** (CC BY 4.0) y 34 libros rusos de los siglos XVIII y XIX (conjunto russian-old-orthography-ocr de nevmenandr, [doi 10.57967/hf/3280](https://doi.org/10.57967/hf/3280), MIT). Las licencias con que se entrena están en `ia/licencias.py`, y cada obra va entera a entrenamiento, validación o prueba.
- Los textos, los PDF, las fotos y las tipografías de cada versión, con sus licencias y enlaces, están en los [créditos del sitio](https://www.minicookies.net/creditos).
- Los libros, las líneas y las tipografías no se publican en este repositorio.

## Resultados
Tasa de error por carácter del OCR del sitio (menos es mejor), en páginas escaneadas reales de Wikisource que no se usaron para entrenar. «Antes» es el sitio con nuestras versiones anteriores de Librarius y Versus; «ahora», con las de este repositorio y **Versus Phone V5**:

| Versión | Páginas | Antes | Ahora |
|---|---|---|---|
| Phone V6 | 300 | 4,05 % | **3,15 %** |
| Phone E V4 | 402 | 4,92 % | **3,90 %** |
| Phone C V3 | 111 | 7,28 % | **5,16 %** |
| Phone O V4 | 42 | 4,03 % | **3,25 %** |

Por idioma, ahora: alemán 4,14 % · inglés 1,17 · español 9,15 · francés 0,94 · italiano 1,17 · portugués 2,26 · catalán 8,14 · checo 0,87 · danés 0,79 · estonio 1,12 · finés 10,52 · croata 1,14 · húngaro 1,64 · neerlandés 3,31 · noruego 0,64 · polaco 1,06 · rumano 2,50 · esloveno 14,07 · sueco 0,84 · turco 10,50 · bielorruso 5,92 · búlgaro 3,80 · macedonio 7,06 · ruso 6,79 · serbio 3,27 · ucraniano 2,31 · chino 3,29 · japonés 5,29 · coreano 1,27.

En un banco aparte de líneas dibujadas con 124 símbolos poco comunes, aciertan el 90,4 % (Phone V6), 88,8 % (Phone E V4), 90,0 % (Phone C V3) y 91,8 % (Phone O V4).

Dos reglas del código del sitio, el corte de líneas que unen dos columnas y la puntuación de ancho completo en chino y japonés, se ajustaron mirando páginas de este mismo conjunto.

## Qué hay aquí
- `ia/modelo.py` (la red), `ia/alfabeto.py` (los signos de cada familia), `ia/entrenar.py` (el entrenamiento) y `ia/generador/` (las líneas sintéticas, los símbolos, las cadenas de cobertura, los pozos de texto y el índice de tipografías).
- `ia/preparar-lineas*.py`, `ia/pdf_lineas.py` y `ia/pool_pdf.py`: líneas reales de PDF digitales y de letra gótica. `ia/extra/`: alfabeto y tipografías de los idiomas orientales, cobertura de caracteres, ruso antiguo y texto sintético. `ia/simbolos/`: la lista de símbolos y las tipografías que no sirven para alguno.
- `corpus/`: los descargadores del corpus y `comun.py` (manifiesto con la licencia de cada obra y partición por obra).
- `ia/metadatos_modelo.py`: versión reducida del módulo que guarda los datos del autor dentro de cada modelo.
- Las rutas de los datos se leen de variables de entorno (`LIBRARIUS_DATOS` y otras). Los nombres E, EE, EC y EO del código son los de los entrenamientos internos; las versiones publicadas llevan nombre con V.

Atribución de OCR-D-GT-VD-SBB: Konstantin Baierer, Maria Federbusch, Mike Gerber, Jörg Lehmann y Clemens Neudecker, Staatsbibliothek zu Berlin – Preußischer Kulturbesitz, [doi 10.5281/zenodo.17395956](https://doi.org/10.5281/zenodo.17395956), licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Todo el código de este repositorio es propio; las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Librarius** reads the text lines of a page: it is the reader of Mini Cookies' text recognition (OCR), together with **Versus** (finds the lines) and **Dispositor** (page structure). It runs fully inside the browser.

- Versions on the site: Librarius Phone V6 (Spanish, English, Portuguese, French, German, Italian), Phone E V4 (17 more Latin-script languages), Phone C V3 (Cyrillic) and Phone O V4 (Simplified Chinese, Japanese, Korean). The four files are in `modelo/` (name, size and SHA-256 in the Spanish section above).
- The texts, PDFs, photos and typefaces of each version, with their licenses and links, are listed in the [site credits](https://www.minicookies.net/en/creditos).
- CRNN (CNN + bidirectional LSTM + CTC) with in-house weights: Phone V6 and Phone O V4 were trained from scratch; Phone E V4 and Phone C V3 start from the weights of another in-house model trained from scratch. About 1.2 M parameters (3.8 M in the East Asian version); it reads lines 32 pixels high. Trained on lines rendered with Google Fonts typefaces (OFL and Apache-2.0) from public-domain or openly licensed text and from symbol sentences written by Gemma 4 12B (Apache-2.0) on an in-house computer, plus, depending on the version, real lines: crops from digital PDFs, blackletter from **OCR-D-GT-VD-SBB** (Konstantin Baierer, Maria Federbusch, Mike Gerber, Jörg Lehmann and Clemens Neudecker, Staatsbibliothek zu Berlin – Preußischer Kulturbesitz, [doi 10.5281/zenodo.17395956](https://doi.org/10.5281/zenodo.17395956), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and 34 Russian books of the 18th and 19th centuries (russian-old-orthography-ocr dataset by nevmenandr, [doi 10.57967/hf/3280](https://doi.org/10.57967/hf/3280), MIT).
- Character error rate of the site's OCR (lower is better) on real scanned Wikisource pages not used for training, with our previous versions of Librarius and Versus → with the ones in this repository and Versus Phone V5: V6 4.05 % → **3.15 %** (300 pages); E V4 4.92 % → **3.90 %** (402); C V3 7.28 % → **5.16 %** (111); O V4 4.03 % → **3.25 %** (42). Figures by language are in the Spanish section above.
- On a separate set of rendered lines with 124 uncommon symbols they get 90.4 % (V6), 88.8 % (E V4), 90.0 % (C V3) and 91.8 % (O V4) right.
- Two rules in the site's code, the splitting of lines that join two columns and the full-width punctuation in Chinese and Japanese, were adjusted by looking at pages of this same test set.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available). The code may be read and studied; **the models may only be used inside the tools of minicookies.net**. Each model file carries the author data and the license inside (`metadata_props`).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). All the code in this repository is our own; the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
