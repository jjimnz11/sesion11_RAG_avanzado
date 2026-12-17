import json
from pathlib import Path
from mejora import ejecutar
preguntas=[
'¿Cómo se llama cuando el modelo se aprende de memoria los ejemplos y luego falla con datos nuevos?',
'¿Cómo puedo evitar que un modelo se aprenda los datos de memoria?',
'¿Cómo se agrupan los datos cuando no tienen etiquetas?',
'¿Para qué se separan unos datos para enseñar al modelo y otros para comprobar si funciona?']
out=Path('resultados/nueva_exploracion');out.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(preguntas):
    archivo=out/f'exploracion_{i+1}.json'
    if archivo.exists(): continue
    r={n:ejecutar(p,m) for n,m in [('antes',False),('despues',True)]}
    archivo.write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print(i+1,[(n,v['consulta'],v['respuesta']) for n,v in r.items()],flush=True)
