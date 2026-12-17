"""Importar ANTES que ragas. Dos arreglos:

1. ragas 0.4.3 importa ChatVertexAI y VertexAI de langchain_community, que ya no existen en la version que usa
   LangChain 1.x (ModuleNotFoundError: langchain_community.chat_models.vertexai). Solo los usa para comprobar
   tipos, asi que registramos dos clases vacias. Si una version futura de ragas lo arregla, esto sobra.
2. ragas envia estadisticas de uso por defecto: las desactivamos (todo se queda en tu portatil).
"""
import os
import sys
import types

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

for ruta, clase in [("langchain_community.chat_models.vertexai", "ChatVertexAI"),
                    ("langchain_community.llms", "VertexAI")]:
    try:
        modulo = __import__(ruta, fromlist=[clase])
        if hasattr(modulo, clase):
            continue
    except ImportError:
        modulo = types.ModuleType(ruta)
        sys.modules[ruta] = modulo
    setattr(modulo, clase, type(clase, (), {}))
