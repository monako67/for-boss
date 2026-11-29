"""SHA-256 корпуса, модели и опубликованной базы; реплики ничего не записывают."""
import hashlib
import json
from pathlib import Path
import config

INDEX_VERSION = 'paragraph-lines-v1'


def corpus_snapshot(docs_dir=None):
    directory = Path(docs_dir) if docs_dir is not None else config.DOCS_DIR
    documents = [(p.name, p.read_bytes()) for p in sorted(directory.glob('*.txt'))]
    if not documents or not any(data.decode('utf-8-sig').strip() for _, data in documents):
        raise ValueError('No nonempty documents')
    return documents


def snapshot_hash(documents):
    digest = hashlib.sha256()
    for name, data in documents:
        encoded = name.encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'big'))
        digest.update(encoded)
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    return digest.hexdigest()


def get_corpus_hash(docs_dir=None):
    return snapshot_hash(corpus_snapshot(docs_dir))


def manifest_path(vector_file=None):
    path = Path(vector_file) if vector_file is not None else config.VECTOR_FILE
    return path.with_suffix(path.suffix + '.manifest.json')


def verified_vectors(vector_file=None, docs_dir=None):
    from rag.vector_store import load_vectors
    path = Path(vector_file) if vector_file is not None else config.VECTOR_FILE
    meta = json.loads(manifest_path(path).read_text(encoding='utf-8'))
    payload = path.read_bytes()
    if (meta['corpus_sha256'] != get_corpus_hash(docs_dir)
            or meta['vectors_sha256'] != hashlib.sha256(payload).hexdigest()
            or meta['model'] != config.EMBEDDING_MODEL
            or meta['index_version'] != INDEX_VERSION):
        raise ValueError('Index is stale or inconsistent')
    records = load_vectors(path)
    # The writer may have published a new generation between reads.
    if path.read_bytes() != payload or not records:
        raise ValueError('Index changed or is empty')
    if {len(item['vector']) for item in records} != {meta['dimensions']}:
        raise ValueError('Incorrect vector dimensions')
    return records, meta


def vectors_are_actual(vector_file=None, docs_dir=None):
    try:
        verified_vectors(vector_file, docs_dir)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
