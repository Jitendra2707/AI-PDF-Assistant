from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.schemas import Chunk
from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained(
    "BAAI/bge-small-en-v1.5"
)


def join_pages(page_data):
    """
    Join all pages into a single string.
    Used for document summarization.
    """

    return "\n".join(page["text"] for page in page_data)


def chunk_document(document_id: str, page_data) -> list[Chunk]:
    """
    Split each page into overlapping token-based chunks.
    Used for RAG.
    """

    chunks = []

    chunk_id = 1

    for page in page_data:

        text = page["text"]

        # Convert page text into tokens
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        start = 0

        while start < len(tokens):

            end = start + CHUNK_SIZE

            chunk_tokens = tokens[start:end]

            # Convert tokens back to text
            chunk_text = tokenizer.decode(
                chunk_tokens,
                skip_special_tokens=True
            )

            chunks.append(
                Chunk(
                    document_id=document_id,
                    chunk_id=chunk_id,
                    page=page["page"],
                    text=chunk_text,
                )
            )

            chunk_id += 1

            # Move forward while keeping overlap
            start += CHUNK_SIZE - CHUNK_OVERLAP
            
    for chunk in chunks:
        print(
            f"Chunk {chunk.chunk_id}: "
            f"{count_tokens(chunk.text)} tokens | "
            f"Page {chunk.page}"
        )

    return chunks

def count_tokens(text: str) -> int:
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )

