import unittest
from unittest.mock import patch,MagicMock
import mejora
class TestMejora(unittest.TestCase):
    def test_reescritura_invalida(self):
        for respuesta in [{},[],{'consulta':''},{'consulta':7},{'consulta':'x'*501}]:
            with patch('mejora.llamar_json',return_value=respuesta):
                self.assertEqual(mejora.reescribir('original'),('original','reescritura_invalida'))
    def test_consulta_generada_no_codificada(self):
        modelo=MagicMock();modelo.max_seq_length=128;modelo.tokenizer.encode.return_value=[1,2]
        with patch('mejora.llamar_json',return_value={'consulta':'  agrupamiento jerárquico  '}),\
             patch('mejora.rag.modelo',return_value=modelo):
            self.assertEqual(mejora.reescribir('pregunta nueva'),('agrupamiento jerárquico','reescrita'))
    def test_consulta_excede_tokens(self):
        modelo=MagicMock();modelo.max_seq_length=128;modelo.tokenizer.encode.return_value=list(range(129))
        with patch('mejora.llamar_json',return_value={'consulta':'términos técnicos'}),\
             patch('mejora.rag.modelo',return_value=modelo):
            self.assertEqual(mejora.reescribir('original'),('original','reescritura_demasiado_larga'))
    def test_json_invalido(self):
        with patch('mejora.llamar_json',side_effect=ValueError):
            self.assertEqual(mejora.reescribir('original')[0],'original')
    def test_error_infraestructura_visible(self):
        with patch('mejora.llamar_json',side_effect=ConnectionError):
            with self.assertRaises(ConnectionError): mejora.reescribir('q')
    def test_misma_pregunta_generador(self):
        c={'id':1,'texto':'texto','distancia':.2}
        with patch('mejora.reescribir',return_value=('técnica','reescrita')),\
             patch('mejora.rag.recuperar',return_value=[c]) as recuperar,\
             patch('mejora.rag.generar',return_value='respuesta') as generar:
            mejora.ejecutar('original',True)
            recuperar.assert_called_once_with('técnica',k=4)
            generar.assert_called_once_with('original',[c])
    def test_sin_contexto_no_llama_llm(self):
        with patch('mejora.rag.recuperar',return_value=[{'distancia':.9}]),\
             patch('rag.urllib.request.urlopen') as http:
            r=mejora.ejecutar('q')
            self.assertEqual(r['respuesta'],'No lo sé');self.assertEqual(r['ruta'],'sin_contexto')
            http.assert_not_called()
if __name__=='__main__':unittest.main()
