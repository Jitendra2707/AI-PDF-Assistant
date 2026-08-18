from app.ai_service import client
from pathlib import Path


PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:

    prompt_path = PROMPT_DIR / filename

    with open(
        prompt_path,
        "r",
        encoding="utf-8",
    ) as file:
        return file.read()

def check_evidence(question: str, chunks) -> bool:

    context = ""

    for chunk in chunks:

        context += f"""
Page {chunk.page}

{chunk.text}

---
"""

    prompt_template = load_prompt(
        "evidence_v1.txt"
    )

    prompt = prompt_template.format(
        context=context,
        question=question,
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )

    result = response.text

    if result is None:
        return False

    result = result.strip().upper()

    return result == "YES"