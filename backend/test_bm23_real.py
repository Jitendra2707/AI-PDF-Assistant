from app.bm25_store import search_bm25
from app.storage import load_documents


documents = load_documents()

if not documents:
    print("No documents found.")
    exit()


document = documents[-1]

document_id = document["document_id"]

print("Testing document:")
print(document.get("original_filename"))
print("Document ID:", document_id)
print("=" * 60)


question = input("Enter your question: ")


results = search_bm25(
    document_id=document_id,
    query=question,
    top_k=5,
)


print("\nBM25 RESULTS")
print("=" * 60)


for result in results:

    chunk = result["chunk"]

    print(f"Chunk ID : {chunk.chunk_id}")
    print(f"Page     : {chunk.page}")
    print(f"Score    : {result['score']:.4f}")
    print(f"Text     : {chunk.text[:500]}")
    print("-" * 60)