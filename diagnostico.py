import json
from pathlib import Path
from mejora import ejecutar,evaluar_relevancia
p=Path('resultados/revision_v3/comparativa_3.json');pares=json.loads(p.read_text())
r={n:evaluar_relevancia(v['pregunta'],v['contextos']) for n,v in pares.items()}
Path('resultados/revision_v3/relevancia.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
print('Relevancia guardada',flush=True)
r={p:ejecutar(p,True) for p in ['¿Cuál es la receta de la tortilla de patatas?',
'¿Cuánto cuesta en euros la matrícula de este curso de Machine Learning?']}
Path('resultados/revision_v3/fallback.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
assert all(v['respuesta']=='No lo sé' for v in r.values())
print('Fallback comprobado',flush=True)
