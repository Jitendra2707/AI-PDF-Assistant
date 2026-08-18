from email.mime import text

from pathlib import Path
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, MAX_SUMMARY_CHARACTERS
from app.schemas import SummaryResponse, QuestionResponse, Source
from app.chunking import join_pages

client = genai.Client(api_key=GEMINI_API_KEY)

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    """
    Load a versioned prompt from the prompts directory.
    """

    prompt_path = PROMPT_DIR / filename

    with open(
        prompt_path,
        "r",
        encoding="utf-8",
    ) as file:
        return file.read()


def summarize_document(page_data):

    print("1. summarize_document() called")

    text = join_pages(page_data)
    print("=" * 60)
    print("TEXT LENGTH:", len(text))
    print(text[:1000])
    print("=" * 60)

    prompt = f"""
Summarize the following document.

Return:
1. A concise overview
2. Five key points
3. Important keywords

Document:

{text[:MAX_SUMMARY_CHARACTERS]}
"""

    print("3. Sending request to Gemini...")

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SummaryResponse,
        ),
    )

    print("4. Gemini response received")

    return response.parsed


def answer_question(question: str, chunks):

    context = ""

    for chunk in chunks:

        context += f"""
Page {chunk.page}

{chunk.text}

---
"""

    prompt_template = load_prompt(
        "answer_v1.txt"
    )

    prompt = prompt_template.format(
        context=context,
        question=question,
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
    )

    sources = []

    for chunk in chunks:

        sources.append(
            Source(
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                preview=chunk.text[:150],
            )
        )

    answer = response.text

    if answer is None:
        answer = "Sorry, I couldn't generate an answer."

    return QuestionResponse(
        answer=answer,
        sources=sources,
    )