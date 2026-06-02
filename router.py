from __future__ import annotations

import re

import weaviate
from sentence_transformers import SentenceTransformer

from retrieval_helpers import bm25_search, dense_search, hybrid_search

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def classify_query(query: str) -> str:
    """
    Return one of:
        factoid
        semantic
        mixed
    """

    q = query.strip()
    q_lower = q.lower()

    # Exact phrase lookup
    if '"' in q or "'" in q:
        return "factoid"

    # Dates, years, figures
    if re.search(r"\d", q):
        return "factoid"

    # Capitalized multi-word entity
    if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", q):
        return "factoid"

    factoid_keywords = [
        "who",
        "when",
        "where",
        "what year",
        "date",
        "born",
        "died",
        "founded",
        "capital",
        "population",
    ]

    if any(word in q_lower for word in factoid_keywords):
        return "factoid"

    semantic_keywords = [
        "explain",
        "describe",
        "compare",
        "difference",
        "advantages",
        "benefits",
        "relationship",
        "how does",
        "why",
        "impact",
        "meaning",
    ]

    if any(word in q_lower for word in semantic_keywords):
        return "semantic"

    if len(q.split()) >= 8:
        return "semantic"

    return "mixed"


def routed_search(
    client: weaviate.Client,
    query: str,
    k: int,
    embedder,
) -> list[str]:
    """
    Dispatch to BM25 / dense / hybrid.
    """

    kind = classify_query(query)

    if kind == "factoid":
        return bm25_search(client, query, k)

    if kind == "semantic":
        return dense_search(client, query, k, embedder)

    return hybrid_search(
        client,
        query,
        k,
        embedder,
        alpha=0.5,
    )