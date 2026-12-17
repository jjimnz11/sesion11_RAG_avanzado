"""Evalúa respuestas guardadas, con sus contextos exactos, sin volver a generarlas."""
import argparse
import json
import math
from pathlib import Path
import ragas_compat
from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness


def main():
    p=argparse.ArgumentParser();p.add_argument('archivo',type=Path);args=p.parse_args()
    pares=json.loads(args.archivo.read_text())
    dataset=EvaluationDataset.from_list([
        {'user_input':r['pregunta'],'response':r['respuesta'],
         'retrieved_contexts':[c['texto'] for c in r['contextos']]}
        for r in pares.values()])
    juez=LangchainLLMWrapper(ChatOllama(model='llama3.1',temperature=0,seed=42,num_ctx=8192,num_predict=2048))
    res=evaluate(dataset,metrics=[Faithfulness()],llm=juez,
                 run_config=RunConfig(timeout=600,max_workers=1,max_retries=2),
                 raise_exceptions=True,show_progress=True)
    filas=res.to_pandas()
    scores={}
    for nombre,(_,fila) in zip(pares,filas.iterrows()):
        n=float(fila['faithfulness'])
        scores[nombre]={'faithfulness':n if math.isfinite(n) else None,
                       'estado':'medido' if math.isfinite(n) else 'no_evaluable'}
    out=args.archivo.with_name(args.archivo.stem+'_ragas.json')
    out.write_text(json.dumps({'ragas':'0.3.9','juez':'llama3.1','scores':scores,
                    'trazas':res.traces},ensure_ascii=False,indent=2,default=str,allow_nan=False))
    print(json.dumps(scores,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
