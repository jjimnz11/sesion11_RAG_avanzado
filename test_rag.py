import unittest
from rag import NO_SE, validar_citas, generar, trocear

class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text) + [0, 0]

class Tests(unittest.TestCase):
    def setUp(self):
        self.chunks = [{'id':1,'texto':'Los modelos aprenden de la experiencia.',
                        'documento':'apuntes.pdf','pagina':5}]

    def test_fuente_inventada(self):
        self.assertEqual(validar_citas({'citas':[{'id':9,'texto':'Los modelos'}]}, self.chunks), NO_SE)

    def test_texto_inventado(self):
        self.assertEqual(validar_citas({'citas':[{'id':1,'texto':'La Luna es de queso'}]}, self.chunks), NO_SE)

    def test_cita_correcta(self):
        r = validar_citas({'citas':[{'id':1,'texto':'Los modelos aprenden de la experiencia.'}]}, self.chunks)
        self.assertIn('[apuntes.pdf, p.5]', r)

    def test_sin_contexto(self):
        self.assertEqual(generar('¿Algo?', []), NO_SE)

    def test_json_invalido(self):
        for datos in ([], {'citas':None}, {'citas':[{'id':[]}]}, {'citas':[]}):
            self.assertEqual(validar_citas(datos,self.chunks), NO_SE)

    def test_limite_tokens_y_cobertura(self):
        texto = 'abcdefghijklmnopqrstuvwxyz' * 8
        chunks = list(trocear(texto, Tokenizer(), limite=128))
        self.assertTrue(all(len(c)+2 <=128 for c in chunks))
        self.assertEqual(''.join(chunks), texto)

if __name__ == '__main__':
    unittest.main()
