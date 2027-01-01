"""Índice de tipografías orientales para el alfabeto eo7: indice-cjk.json más las letras de las normas que cada fuente dibuja de verdad.
Uso (desde ia/): LIBRARIUS_ALFABETO=eo7 py extra/indice-cjk-eo7.py"""
import os
import json,sys
sys.path.insert(0,'.')
import alfabeto
from pathlib import Path; from fontTools.ttLib import TTFont; from collections import Counter
R=Path(os.environ.get('LIBRARIUS_DATOS', 'datos') + '/tipografias'); d=json.loads((R/'indice-cjk.json').read_text(encoding='utf-8')); print(list(d[0])[:12],len(d))
c=Counter()
for e in d:
    m=TTFont(str(R/e['archivo']),lazy=True).getBestCmap() or {}; ext=set(e.get('ext',''))
    n=''.join(x for x in dict.fromkeys(alfabeto.NORMAS_ORIENTALES) if ord(x) in m and x not in ext and x in alfabeto.ALFABETO[-1600:]); e['ext']=e.get('ext','')+n; c.update(n)
(R/'indice-cjk-eo7.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
nu=[x for x in dict.fromkeys(alfabeto.NORMAS_ORIENTALES)][:]; faltan=[x for x in alfabeto.ALFABETO if x in set(alfabeto.NORMAS_ORIENTALES) and not any(x in e['ext'] for e in d)]
print('sin ninguna fuente',len(faltan),faltan[:20]); print('fuentes por letra nueva: mín',min(c.values()),'mediana',sorted(c.values())[len(c)//2],'letras',len(c))
