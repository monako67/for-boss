"""Единственный писатель: блокировка, снимок документов, атомарная публикация."""
import fcntl
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import config
from corpus_hash import (corpus_snapshot, snapshot_hash, get_corpus_hash,
                         vectors_are_actual, manifest_path, INDEX_VERSION)
from rag.corpus import split_into_chunks
from rag.vector_store import build_vectors


def atomic_write(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        import os
        os.fsync(handle.fileno())
    temporary.chmod(0o644)
    temporary.replace(path)


def update(force=False):
    path = config.VECTOR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Warm the shared model cache even when an existing index is current.
        from rag.embedder import get_model
        get_model()
        if not force and vectors_are_actual():
            print('Index is current', flush=True)
            return False
        snapshot = corpus_snapshot()
        before = snapshot_hash(snapshot)
        documents = [dict(source=name, text=data.decode('utf-8-sig').strip())
                     for name, data in snapshot if data.decode('utf-8-sig').strip()]
        records = build_vectors(split_into_chunks(documents))
        if not records or {len(item['vector']) for item in records} != {384}:
            raise ValueError('Invalid generated vectors')
        payload = json.dumps(records, ensure_ascii=False, indent=2).encode('utf-8')
        if before != get_corpus_hash():
            raise RuntimeError('Documents changed during indexing; old index preserved')
        meta = dict(corpus_sha256=before, vectors_sha256=hashlib.sha256(payload).hexdigest(),
                    model=config.EMBEDDING_MODEL, index_version=INDEX_VERSION,
                    dimensions=384, chunks=len(records),
                    created_at=datetime.now(timezone.utc).isoformat())
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        for old in [path, manifest_path(path)]:
            if old.exists():
                shutil.copy2(old, old.with_name(old.name + '.backup-' + stamp))
        atomic_write(path, payload)
        atomic_write(manifest_path(path), json.dumps(meta, indent=2).encode('utf-8'))
        print(json.dumps(meta), flush=True)
        return True


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true')
    update(parser.parse_args().force)
