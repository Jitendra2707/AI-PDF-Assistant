from app.reranker import rerank_chunks
from app.schemas import Chunk


chunks = [

    Chunk(
        document_id="test",
        chunk_id=1,
        page=1,
        text="Python is a programming language commonly used for machine learning and data science.",
    ),

    Chunk(
        document_id="test",
        chunk_id=2,
        page=2,
        text="FastAPI is a modern Python framework for building APIs.",
    ),

    Chunk(
        document_id="test",
        chunk_id=3,
        page=3,
        text="Qdrant is a vector database designed for similarity search.",
    ),
]


query = "Which technology is used to build APIs?"

results = rerank_chunks(
    query=query,
    chunks=chunks,
    top_k=3,
)


for result in results:

    chunk = result["chunk"]

    print(
        f"Chunk {chunk.chunk_id} | "
        f"Page {chunk.page} | "
        f"Score: {result['score']:.4f}"
    )

    print(chunk.text)
    print("-" * 60)