"""Normalized dense embeddings with content-addressed SQLite cache."""
import hashlib
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from threading import RLock

LOCK = RLock()


@lru_cache(maxsize=2)
def encoder(model_name, revision, device):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("임베딩 검색은 requirements-retrieval.txt 설치가 필요합니다.") from error
    return SentenceTransformer(model_name, revision=revision, device=device)


def dense_scores(chunks, query):
    import numpy as np
    name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    revision = os.getenv("EMBEDDING_REVISION", "main")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    cache = Path(os.getenv("EMBEDDING_CACHE", str(Path(__file__).parent / "data/embeddings.sqlite3")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with LOCK:
        model = encoder(name, revision, device)
        # Include the resolved model commit when available so upgrades invalidate old vectors.
        commit = getattr(model[0].auto_model.config, "_commit_hash", None)
        namespace = json.dumps([name, revision, commit, model.max_seq_length, "normalized-v1"])
        keys = [hashlib.sha256((namespace + chunk["text"]).encode()).hexdigest() for chunk in chunks]
        connection = sqlite3.connect(cache, timeout=30)
        try:
            connection.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)")
            vectors = []
            for key, chunk in zip(keys, chunks):
                row = connection.execute("SELECT vector FROM embeddings WHERE key=?", (key,)).fetchone()
                if row:
                    vector = json.loads(row[0])
                else:
                    # Reject oversized chunks instead of silently embedding a truncated quote.
                    if len(model.tokenizer.encode(chunk["text"])) > model.max_seq_length:
                        raise ValueError("임베딩 입력이 너무 깁니다. 문서 원문에 문장/문단 구분을 넣어 주세요.")
                    vector = model.encode([chunk["text"]], normalize_embeddings=True)[0].tolist()
                    connection.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?)", (key, json.dumps(vector)))
                vectors.append(vector)
            if len(model.tokenizer.encode(query)) > model.max_seq_length:
                raise ValueError("검색 질문이 임베딩 입력 한도를 초과했습니다.")
            query_vector = model.encode([query], normalize_embeddings=True)[0]
            connection.commit()
            return (np.asarray(vectors) @ query_vector).tolist()
        finally:
            connection.close()
