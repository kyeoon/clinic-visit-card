"""Small-corpus BM25 retrieval with Korean character bigrams."""
import math
import re
import os
from collections import Counter


def tokens(text):
    words = re.findall(r"[가-힣a-z0-9]+", text.lower())
    return words + [word[i:i + 2] for word in words for i in range(len(word) - 1)]


def chunk_sources(sources):
    chunks = []
    for source in sources:
        for index, text in enumerate(re.split(r"(?<=[.!?])\s+|\n+", source["text"])):
            if text.strip():
                chunks.append({**source, "id": f"{source['id']}#{index}", "text": text.strip()})
    return chunks


def bm25_scores(chunks, query):
    counts = [Counter(tokens(chunk["text"])) for chunk in chunks]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) or 1
    query_tokens = set(tokens(query))
    scores = []
    for count, length in zip(counts, lengths):
        score = 0
        for token in query_tokens:
            frequency = sum(token in entry for entry in counts)
            idf = math.log(1 + (len(counts) - frequency + .5) / (frequency + .5))
            tf = count[token]
            score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / average))
        scores.append(score)
    return scores


def retrieve(sources, query, top_k=4, method=None):
    method = method or os.getenv("RETRIEVAL_METHOD", "bm25")
    if method not in {"bm25", "dense", "hybrid"}:
        raise ValueError("RETRIEVAL_METHOD must be bm25, dense or hybrid")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    chunks = chunk_sources(sources)
    if not chunks:
        return []
    if method == "bm25":
        scores = bm25_scores(chunks, query)
    else:
        from embedding_search import dense_scores
        scores = dense_scores(chunks, query)
        if method == "hybrid":
            rankings = [sorted(range(len(chunks)), key=lambda i: (-values[i], i))
                        for values in (bm25_scores(chunks, query), scores)]
            scores = [0.0] * len(chunks)
            for ranking in rankings:
                for rank, index in enumerate(ranking, start=1):
                    scores[index] += 1 / (60 + rank)
    selected = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:top_k]
    return [chunks[i] for i in sorted(selected)]
