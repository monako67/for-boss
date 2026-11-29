import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import config
from corpus_hash import get_corpus_hash, manifest_path, INDEX_VERSION
from health import create_app


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.docs = self.root / 'docs'
        self.docs.mkdir()
        (self.docs / 'qa.txt').write_text('QA tests software', encoding='utf-8')
        self.vectors = self.root / 'vectors.json'
        self.vectors.write_text(json.dumps([dict(source='qa.txt',text='QA tests',vector=[1.0]*384)]))
        for name, value in [('DOCS_DIR',self.docs),('VECTOR_FILE',self.vectors),
                            ('HISTORY_FILE',self.root/'history.json')]:
            p = patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.publish_manifest()
        self.client = self.enterContext(TestClient(create_app(lambda: None)))

    def publish_manifest(self):
        manifest_path().write_text(json.dumps(dict(corpus_sha256=get_corpus_hash(),
            vectors_sha256=hashlib.sha256(self.vectors.read_bytes()).hexdigest(),
            model=config.EMBEDDING_MODEL,index_version=INDEX_VERSION,dimensions=384)))

    def test_health_ready_swagger(self):
        for path in ['/healthz','/readyz','/docs','/openapi.json']:
            self.assertEqual(self.client.get(path).status_code,200)

    def test_missing_and_stale_index(self):
        (self.docs/'qa.txt').write_text('changed')
        self.assertEqual(self.client.get('/readyz').status_code,503)
        self.assertEqual(self.client.post('/chat',json={'message':'привет'}).status_code,503)
        self.assertEqual(self.client.get('/healthz').status_code,200)
        self.vectors.unlink()
        self.assertEqual(self.client.get('/readyz').status_code,503)

    def test_corruption_and_wrong_dimensions(self):
        self.vectors.write_text('invalid')
        self.assertEqual(self.client.get('/readyz').status_code,503)
        self.vectors.write_text(json.dumps([dict(source='a',text='b',vector=[1])]))
        self.publish_manifest()
        self.assertEqual(self.client.get('/readyz').status_code,503)

    def test_real_greeting_calculator_and_isolation(self):
        first = self.client.post('/chat',json={'message':'привет'})
        self.assertEqual(first.status_code,200)
        self.assertIn('консультант', first.json()['answer'])
        second = self.client.post('/chat',json={'message':'12 * 5'})
        self.assertEqual(second.json()['answer'],'Результат: 60')
        self.assertEqual(len(second.json()['history']),2)
        third = self.client.post('/chat',json={'message':'2+3','history':first.json()['history']})
        self.assertEqual(len(third.json()['history']),4)
        self.assertFalse(config.HISTORY_FILE.exists())

    def test_validation(self):
        for body in [{'message':''},{'message':'   '},{'message':'x'*4001},
                     {'message':'x','mode':'bad'},
                     {'message':'x','history':[{'role':'assistant','content':'x'}]}]:
            self.assertEqual(self.client.post('/chat',json=body).status_code,422)

    def test_llm_error_hides_secret(self):
        with patch('health.RequestBot.answer',side_effect=RuntimeError('secret-token')):
            response = self.client.post('/chat',json={'message':'q'})
        self.assertEqual(response.status_code,503)
        self.assertNotIn('secret-token', response.text)

    def test_model_unavailable(self):
        def fail():
            raise RuntimeError('offline')
        with TestClient(create_app(fail)) as client:
            self.assertEqual(client.get('/healthz').status_code,200)
            self.assertEqual(client.get('/readyz').status_code,503)
