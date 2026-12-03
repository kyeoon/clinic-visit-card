"""Small-corpus BM25 retrieval with Korean character bigrams."""
import math
import re
from collections import Counter


def tokens(text):
    words = re.findall(r"[가-힣a-z0-9]+", text.lower())
    return words + [word[i:i + 2] for word in words for i in range(len(word) - 1)]


def retrieve(sources, query, top_k=4):
    chunks = []
    for source in sources:
        for index, text in enumerate(re.split(r"(?<=[.!?])\s+|\n+", source["text"])):
            if text.strip():
                chunks.append({**source, "id": f"{source['id']}#{index}", "text": text.strip()})
    if not chunks:
        return []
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
    selected = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:top_k]
    return [chunks[i] for i in sorted(selected)]
