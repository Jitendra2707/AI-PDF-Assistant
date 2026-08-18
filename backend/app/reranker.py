from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(MODEL_NAME)


def rerank_chunks(
    query: str,
    chunks,
    top_k: int = 5,
):
    """
    Rerank retrieved chunks using a cross-encoder.
    """

    if not chunks:
        return []

    pairs = [
        [query, chunk.text]
        for chunk in chunks
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    results = []

    for chunk, score in ranked[:top_k]:

        results.append(
            {
                "chunk": chunk,
                "score": float(score),
            }
        )

    return results