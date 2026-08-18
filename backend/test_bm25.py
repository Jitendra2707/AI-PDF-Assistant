from app.bm25_store import create_bm25_index, search_bm25
from app.schemas import Chunk


chunks = [
    Chunk(
        document_id="test",
        chunk_id=1,
        page=1,
        text="Python is a programming language used for machine learning.",
    ),

    Chunk(
        document_id="test",
        chunk_id=2,
        page=2,
        text="FastAPI is a Python framework used to build APIs.",
    ),

    Chunk(
        document_id="test",
        chunk_id=3,
        page=3,
        text="Qdrant is a vector database used for semantic search.",
    ),
]


create_bm25_index("test", chunks)


results = search_bm25(
    "test",
    "Python programming",
    top_k=2,
)


for result in results:

    chunk = result["chunk"]

    print(
        f"Chunk: {chunk.chunk_id}"
    )

    print(
        f"Page: {chunk.page}"
    )

    print(
        f"Score: {result['score']}"
    )

    print(
        f"Text: {chunk.text}"
    )

    print("--------------------")