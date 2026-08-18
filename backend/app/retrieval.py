from app.vector_store import search_chunks
from app.bm25_store import search_bm25
from app.reranker import rerank_chunks


RRF_K = 60


def hybrid_search(
    document_id: str,
    query: str,
    top_k: int = 5,
    retrieval_k: int = 10,
):
    """
    Retrieve relevant chunks using:
    1. Qdrant vector search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion (RRF)
    4. Cross-encoder reranking

    Returns the final top_k reranked chunks.
    """

    # -----------------------------------
    # Step 1: Vector search
    # -----------------------------------

    vector_results = search_chunks(
        document_id=document_id,
        query=query,
        limit=retrieval_k,
    )

    # -----------------------------------
    # Step 2: BM25 search
    # -----------------------------------

    bm25_results = search_bm25(
        document_id=document_id,
        query=query,
        top_k=retrieval_k,
    )

    # -----------------------------------
    # Step 3: RRF Fusion
    # -----------------------------------

    combined_scores = {}
    chunk_map = {}

    # Vector results
    for rank, chunk in enumerate(
        vector_results,
        start=1,
    ):

        key = (
            chunk.document_id,
            chunk.chunk_id,
        )

        rrf_score = 1 / (RRF_K + rank)

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + rrf_score
        )

        chunk_map[key] = chunk

    # BM25 results
    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):

        chunk = result["chunk"]

        key = (
            chunk.document_id,
            chunk.chunk_id,
        )

        rrf_score = 1 / (RRF_K + rank)

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + rrf_score
        )

        chunk_map[key] = chunk

    # -----------------------------------
    # Step 4: Rank hybrid candidates
    # -----------------------------------

    ranked_candidates = sorted(
        combined_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    candidate_chunks = [
        chunk_map[key]
        for key, _ in ranked_candidates
    ]

    # -----------------------------------
    # Step 5: Cross-encoder reranking
    # -----------------------------------

    reranked_results = rerank_chunks(
        query=query,
        chunks=candidate_chunks,
        top_k=top_k,
    )

    # -----------------------------------
    # Debugging information
    # -----------------------------------

    print("\n========== HYBRID RETRIEVAL ==========")

    print("\nVector results:")
    for rank, chunk in enumerate(
        vector_results,
        start=1,
    ):
        print(
            f"{rank}. Chunk {chunk.chunk_id} "
            f"| Page {chunk.page} "
            f"| Score {chunk.score:.4f}"
        )

    print("\nBM25 results:")
    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):
        chunk = result["chunk"]

        print(
            f"{rank}. Chunk {chunk.chunk_id} "
            f"| Page {chunk.page} "
            f"| Score {result['score']:.4f}"
        )

    print("\nReranked results:")

    for rank, result in enumerate(
        reranked_results,
        start=1,
    ):
        chunk = result["chunk"]

        print(
            f"{rank}. Chunk {chunk.chunk_id} "
            f"| Page {chunk.page} "
            f"| Score {result['score']:.4f}"
        )

        print(
            f"   {chunk.text[:300]}"
        )

    print("=======================================\n")

    return reranked_results