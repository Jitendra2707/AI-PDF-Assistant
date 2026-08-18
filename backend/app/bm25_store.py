from rank_bm25 import BM25Okapi


# Stores BM25 indexes for documents
bm25_indexes = {}

# Stores the original chunks corresponding to each BM25 index
bm25_chunks = {}


def tokenize(text: str):
    """
    Convert text into tokens for BM25.
    """

    return text.lower().split()


def create_bm25_index(document_id: str, chunks):
    """
    Create a BM25 index for a document.
    """

    if not chunks:
        return

    tokenized_chunks = [
        tokenize(chunk.text)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    bm25_indexes[document_id] = bm25
    bm25_chunks[document_id] = chunks

    print(
        f"BM25 index created for document {document_id} "
        f"with {len(chunks)} chunks."
    )

def search_bm25(
    document_id: str,
    query: str,
    top_k: int = 5,
):
    """
    Search a document using BM25.
    """

    if document_id not in bm25_indexes:
        print(
            f"No BM25 index found for document {document_id}"
        )
        return []

    bm25 = bm25_indexes[document_id]
    chunks = bm25_chunks[document_id]

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    results = []

    for index in ranked_indexes[:top_k]:

        results.append(
            {
                "chunk": chunks[index],
                "score": float(scores[index]),
            }
        )

    return results

def delete_bm25_index(document_id: str):
    """
    Delete the BM25 index for a document.
    """

    bm25_indexes.pop(document_id, None)
    bm25_chunks.pop(document_id, None)

    print(
        f"BM25 index deleted for document {document_id}."
    )