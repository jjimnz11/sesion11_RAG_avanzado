# Sesión 11 · Mejora de mi RAG con reescritura de consultas

**Jesús Jiménez**

En esta práctica he continuado el RAG que hice en la sesión 10 sobre mis apuntes de Machine Learning. He añadido un paso de **reescritura de la consulta** para buscar con términos más específicos y he comparado la respuesta con la del sistema original.

He mantenido los tres PDF, los 237 fragmentos, el modelo de embeddings, PGVector y llama3.1. También he conservado los cuatro resultados de búsqueda, el umbral de distancia de 0,65 y la validación de citas. Así puedo observar qué cambia al modificar únicamente la consulta de búsqueda.

## Comparativa antes y después

He utilizado exactamente la misma pregunta en las dos versiones:

> ¿Cómo se agrupan los datos cuando no tienen etiquetas?

En el RAG básico busco con esa pregunta. En la versión mejorada, el modelo la convierte en **«clustering sin etiquetas»** para recuperar los documentos. Después, el generador recibe la pregunta original en ambos casos.

### Antes: RAG básico

> Estructuras de datos Podemos hacer “conjuntos” de cosas y agruparlas de formas específicas. [Machine Learning - Bloque 1.pdf, p.16]

### Después: con reescritura

> Dado un set de datos, nuestro objetivo será encontrar grupos (clusters) en los cuales las instancias pertenecientes sean parecidas (estén “cerca”). [Machine Learning - Bloque 3.pdf, p.22]

| Resultado | Antes | Después |
|---|---:|---:|
| Fidelidad (*faithfulness*) de RAGAS | **0,50** | **0,67** |
| Nota del fragmento citado, según el evaluador de relevancia | 5/10 | 10/10 |

La respuesta inicial hablaba de estructuras de Python. Con la reescritura, he obtenido una respuesta que explica la idea del clustering: agrupar instancias parecidas. La fidelidad ha aumentado aproximadamente 0,17 puntos sobre 1.

He guardado las respuestas, las consultas y los fragmentos utilizados en `resultados/revision_v3/comparativa_3.json`. Las puntuaciones y las trazas de RAGAS están en `resultados/revision_v3/comparativa_3_ragas.json`.

## Cómo he implementado la mejora

En `mejora.py` he añadido una función que pide a llama3.1 entre dos y seis términos técnicos específicos relacionados con la pregunta. Le pido que conserve su finalidad y evite palabras demasiado generales, como «Machine Learning», que en mis pruebas recuperaban temarios y encabezados.

La consulta la genera el modelo: no he fijado «clustering sin etiquetas» en el código. Compruebo que la salida tenga el formato esperado, no esté vacía y respete los límites de longitud y tokens. Si no pasa esas comprobaciones, utilizo la pregunta original.

He conservado `rag.py` de la sesión 10 sin cambios. La respuesta sigue construyéndose con citas literales que el código comprueba contra los fragmentos recuperados.

## Cómo he medido la fidelidad

He utilizado `Faithfulness` de RAGAS 0.3.9 con llama3.1 como juez local, temperatura 0, semilla 42, contexto de 8192 tokens y ejecución secuencial.

Para cada versión he enviado a RAGAS la pregunta original, la respuesta completa y los textos que recibió el generador. He reutilizado la respuesta básica que ya tenía guardada y la he evaluado junto con la nueva usando la misma configuración.

El juez ha considerado respaldada **una de dos afirmaciones antes** y **dos de tres después**. Por eso los valores son 0,50 y 0,6667, que en la tabla he redondeado a 0,67.

Al revisar las trazas, he visto que la nota final no llega a 1 porque el juez trata la cita bibliográfica como otra afirmación y no encuentra el nombre completo del PDF en los textos evaluados. Los metadatos de fuente están guardados en el registro, pero a RAGAS le paso solo el texto de cada fragmento. He mantenido ese mismo procedimiento en ambas versiones.

Esta métrica comprueba el respaldo de la respuesta en el contexto. No mide por sí sola si la respuesta es completa o si contesta bien a la pregunta. Además, el juez es un modelo pequeño, así que he revisado también las respuestas y sus fuentes.

## Evaluación de relevancia

He añadido una comprobación posterior que puntúa cada fragmento frente a la pregunta original:

- **7-10:** correcto.
- **4-6:** ambiguo.
- **1-3:** incorrecto.

La utilizo para analizar lo recuperado, sin cambiar el orden ni filtrar el contexto de la comparación.

| Versión | Notas, en orden de recuperación |
|---|---|
| Antes | 1, 10, 1, 5 |
| Después | 10, 10, 10, 5 |

He guardado las notas y sus motivos en `resultados/revision_v3/relevancia.json`.

El evaluador considera relevantes uno de cuatro fragmentos antes y tres de cuatro después. Al revisarlos, creo que es demasiado generoso con algunos textos sobre métricas de clustering. Todos los fragmentos finales tratan del tema, pero solo el de la página 22 explica directamente el criterio de agrupación.

Ese fragmento ya aparecía en la búsqueda básica, acompañado de una portada y contenidos de Python. Con la reescritura cambia el resto del contexto y el generador elige la cita adecuada. El fragmento útil queda tercero en la nueva búsqueda.

## Qué ocurre cuando no hay información suficiente

He mantenido una estrategia de fallback local:

- Si la reescritura es inválida, vuelvo a la pregunta original.
- Si ningún fragmento pasa el umbral de distancia, devuelvo `No lo sé` sin llamar al generador.
- Si la respuesta no aporta citas literales válidas, también devuelvo `No lo sé`.
- Si falla una conexión, muestro el error para distinguirlo de una falta de información.

He probado estos dos casos con la versión final:

| Pregunta | Respuesta | Comportamiento |
|---|---|---|
| ¿Cuál es la receta de la tortilla de patatas? | No lo sé | No hay contexto que pase el umbral. |
| ¿Cuánto cuesta en euros la matrícula de este curso de Machine Learning? | No lo sé | Hay contexto relacionado, pero no aporta una respuesta válida. |

Los resultados están en `resultados/revision_v3/fallback.json`. No he añadido búsqueda web: si mis apuntes no permiten responder, el sistema se abstiene. Una reescritura válida que empeore la búsqueda no activa automáticamente otro intento.

## Pruebas y limitaciones

He pasado **13 pruebas unitarias** sobre validación de citas, límites de texto, reescrituras inválidas, conservación de la pregunta original y abstención sin llamar al modelo.

Durante las pruebas he comparado varias formas de reescribir. La primera daba una respuesta parcial y mantenía la fidelidad en 0,50. Al añadir términos a la pregunta completa, obtuve `No lo sé`. Finalmente, la consulta con términos específicos produjo la respuesta sobre clustering. He conservado los resultados anteriores en `resultados/` y las versiones de desarrollo en `historial/`.

También he probado otras tres preguntas. En ellas todavía aparecen problemas: la respuesta deja de nombrar el sobreajuste, contesta solo «Regularización» o se abstiene al preguntar para qué se separan los datos. Por tanto, he demostrado una mejora en el ejemplo principal, pero no puedo afirmar que funcione mejor con cualquier pregunta.

He ajustado la consulta sobre estos ejemplos durante el desarrollo; no son un conjunto de evaluación independiente. Elegí la última versión por la pertinencia de su respuesta antes de medirla con RAGAS.

## Archivos de la entrega

| Archivo | Qué contiene |
|---|---|
| `sesion 11 entrega jesus jimenez.pdf` | Resumen de la práctica, comparación, métricas y conclusiones. |
| `README.md` | Explicación del proyecto y pasos para ejecutarlo. |
| `mejora.py` | Reescritura de consultas y evaluación de relevancia. |
| `rag.py` | RAG original de la sesión 10. |
| `comparar.py` | Ejecución de ambas versiones con la misma pregunta. |
| `evaluar.py` | Evaluación de las respuestas guardadas con RAGAS. |
| `resultados/revision_v3/comparativa_3.json` | Pregunta, respuestas y contextos de la comparación final. |
| `resultados/revision_v3/comparativa_3_ragas.json` | Valores de fidelidad y trazas del juez. |
| `resultados/revision_v3/relevancia.json` | Notas y motivos de relevancia de cada fragmento. |
| `resultados/revision_v3/fallback.json` | Pruebas reales de abstención. |
| `test_rag.py` y `test_mejora.py` | Pruebas unitarias. |
| `explorar.py` y `diagnostico.py` | Comparaciones adicionales y comprobaciones de relevancia y fallback. |
| `ragas_compat.py` | Compatibilidad de las dependencias de RAGAS y desactivación de su telemetría. |
| `requirements-lock.txt`, `.env.example` y `compose.yaml` | Dependencias y configuración para preparar el proyecto. |

## Cómo lo ejecuto en mi equipo

Desde la carpeta del proyecto, con Docker y Ollama encendidos:

```bash
.venv/bin/python comparar.py
.venv/bin/python evaluar.py resultados/comparativa_nueva.json
.venv/bin/python -m unittest -v
```

La nueva ejecución se guarda en `resultados/comparativa_nueva.json`, para conservar la comparación entregada. En mi equipo reutilizo la base de datos de la sesión 10 en el puerto 5549 y la caché del modelo de embeddings. El entorno `.venv` está enlazado al entorno local preparado para esta práctica.

## Cómo preparar una instalación nueva

He utilizado Python 3.13, Docker y Ollama. Para instalar el proyecto desde el ZIP:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
cp .env.example .env
mkdir -p docs_privados
```

Antes de continuar, hay que añadir los tres PDF originales a `docs_privados/`. Después:

```bash
docker compose up -d --wait
ollama pull llama3.1
python rag.py ingestar
python comparar.py
python evaluar.py resultados/comparativa_nueva.json
python -m unittest -v
```

Ollama debe estar abierto. La configuración de ejemplo utiliza una base de datos independiente en el puerto 5550. La ingesta sustituye la colección `sesion10_rag`, por lo que utilizo esa base independiente para una instalación nueva.

He dejado fuera del ZIP los PDF completos de mis apuntes, las credenciales, las cachés y el entorno de Python. Sí he incluido las respuestas y los fragmentos utilizados para poder revisar la comparación sin ejecutar el proyecto. Para reproducir exactamente la recuperación hacen falta los mismos PDF; con otros documentos los resultados cambiarán.

## Referencias

- Material de las sesiones 10 y 11 y repositorio `crag-chatbot`.
- [Documentación de evaluación de RAGAS](https://docs.ragas.io/en/stable/getstarted/rag_eval/).
