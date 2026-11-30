import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import config
from corpus_hash import get_corpus_hash, vectors_are_actual
from update_vectors import update


class IndexerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.docs = self.root/'docs'
        self.docs.mkdir()
        (self.docs/'a.txt').write_text('One\nTwo',encoding='utf-8')
        self.vectors = self.root/'vectors.json'
        for name,value in [('DOCS_DIR',self.docs),('VECTOR_FILE',self.vectors)]:
            p=patch.object(config,name,value)
            p.start()
            self.addCleanup(p.stop)
        p=patch('rag.embedder.get_model')
        p.start()
        self.addCleanup(p.stop)
        p=patch('rag.vector_store.embed_batch',side_effect=lambda texts:[[1.0]*384 for _ in texts])
        self.embed=p.start()
        self.addCleanup(p.stop)

    def test_first_build_and_skip_and_changed_document(self):
        self.assertTrue(update())
        self.assertTrue(vectors_are_actual())
        payload=self.vectors.read_bytes()
        self.assertFalse(update())
        self.assertEqual(self.embed.call_count,1)
        (self.docs/'a.txt').write_text('Three')
        self.assertFalse(vectors_are_actual())
        self.assertTrue(update())
        backups=list(self.root.glob('vectors.json.backup-*'))
        self.assertEqual(backups[0].read_bytes(),payload)

    def test_add_delete_rename_change_hash(self):
        before=get_corpus_hash()
        (self.docs/'a.txt').rename(self.docs/'b.txt')
        self.assertNotEqual(get_corpus_hash(),before)
        before=get_corpus_hash()
        (self.docs/'c.txt').write_text('more')
        self.assertNotEqual(get_corpus_hash(),before)
        (self.docs/'c.txt').unlink()
        self.assertEqual(get_corpus_hash(),before)

    def test_mid_build_change_preserves_old_index(self):
        update()
        old=self.vectors.read_bytes()
        def mutate(texts):
            (self.docs/'a.txt').write_text('Changed during build')
            return [[1.0]*384 for _ in texts]
        self.embed.side_effect=mutate
        with self.assertRaises(RuntimeError):
            update(force=True)
        self.assertEqual(self.vectors.read_bytes(),old)

    def test_failed_build_preserves_old_index(self):
        update()
        old=self.vectors.read_bytes()
        self.embed.side_effect=RuntimeError('failure')
        with self.assertRaises(RuntimeError):
            update(force=True)
        self.assertEqual(self.vectors.read_bytes(),old)

    def test_empty_corpus_refused(self):
        (self.docs/'a.txt').write_text(' ')
        with self.assertRaises(ValueError):
            update()
