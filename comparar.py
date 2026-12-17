import argparse
import json
from pathlib import Path
from mejora import ejecutar
p=argparse.ArgumentParser(description='Compara la misma pregunta sin y con reescritura')
p.add_argument('pregunta',nargs='?',default='¿Cómo se agrupan los datos cuando no tienen etiquetas?')
p.add_argument('--salida',type=Path,default=Path('resultados/comparativa_nueva.json'))
a=p.parse_args()
r={n:ejecutar(a.pregunta,m) for n,m in [('antes',False),('despues',True)]}
a.salida.parent.mkdir(parents=True,exist_ok=True)
a.salida.write_text(json.dumps(r,ensure_ascii=False,indent=2))
print(json.dumps(r,ensure_ascii=False,indent=2))
