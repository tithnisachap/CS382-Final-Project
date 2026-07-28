"""
Generation: turn retrieved chunks into a grounded answer.

Modes:
- extractive: Produces a clean answer straight from the top retrieved chunk
  (no API key needed).
- llm: Sends the retrieved chunks to Groq (Llama models) as context and asks
  it to answer strictly from them (requires GROQ_API_KEY).

Both modes refuse to answer when nothing relevant was retrieved.
"""

import os
import re
from typing import List, Tuple

from groq import Groq

from .ingest import Chunk

MIN_CONFIDENCE = 0.35

# llama-3.1-8b-instant: much faster time-to-first-token, 14,400 free
# requests/day — good default for a live demo. Swap to llama-3.3-70b-versatile
# via GROQ_MODEL if you want higher answer quality over speed.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

SYSTEM_PROMPT = """You are a knowledge assistant for a Cartoon Network RAG (Retrieval-Augmented Generation) system.

Answer ONLY using the provided context passages.

Rules:
1. Only use facts found in the context.
2. Never invent information.
3. If the context is insufficient, clearly say so.
4. Cite the document title in brackets whenever you mention facts.
5. Keep answers concise.
"""


def clean_text(text: str) -> str:
    text = re.sub(r"\[[0-9]+\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _low_confidence_message(best_score: float) -> str:
    return (
        "I don't have enough relevant information in the indexed documents "
        "to answer that confidently.\n\n"
        f"(Similarity: {best_score:.2f})"
    )


def extractive_answer(
    query: str,
    retrieved: List[Tuple[Chunk, float]],
    min_confidence: float = MIN_CONFIDENCE,
) -> str:

    if not retrieved:
        return "I couldn't find any information related to your question."

    best_chunk, score = retrieved[0]

    if score < min_confidence:
        return _low_confidence_message(score)

    text = clean_text(best_chunk.text)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    answer = " ".join(sentences[:3])

    return (
        f"**Answer:**\n\n{answer}\n\n"
        f"**Source:** {best_chunk.doc_title}\n"
        f"**Similarity Score:** {score:.2f}"
    )


def llm_answer(
    query: str,
    retrieved: List[Tuple[Chunk, float]],
    min_confidence: float = MIN_CONFIDENCE,
) -> str:

    if not retrieved:
        return "I couldn't find any information related to your question."

    best_score = retrieved[0][1]

    if best_score < min_confidence:
        return _low_confidence_message(best_score)

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return (
            "[LLM mode not configured — set GROQ_API_KEY]\n\n"
            + extractive_answer(query, retrieved, min_confidence)
        )

    context = "\n\n".join(
        f"[{i+1}] Source: {chunk.doc_title}\n{chunk.text}"
        for i, (chunk, _) in enumerate(retrieved)
    )

    user_message = f"""Context passages:

{context}

Question:
{query}
"""

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ],
            temperature=0.2,
            max_tokens=800,
        )
    except Exception as e:
        return (
            "Groq Error\n\n"
            f"{type(e).__name__}: {e}"
        )

    if not response.choices:
        return "[The model returned no response.]"

    answer = response.choices[0].message.content

    if not answer:
        return "[The model returned an empty response.]"

    sources = ", ".join(
        sorted({chunk.doc_title for chunk, _ in retrieved})
    )

    return f"{answer}\n\n**Sources consulted:** {sources}"


def llm_answer_stream(query: str, retrieved: List[Tuple[Chunk, float]]):
    """Same as llm_answer, but yields text chunks as Groq generates them so
    the UI can render tokens incrementally instead of waiting for the full
    response. Caller must already have checked confidence + API key."""

    context = "\n\n".join(
        f"[{i+1}] Source: {chunk.doc_title}\n{chunk.text}"
        for i, (chunk, _) in enumerate(retrieved)
    )

    user_message = f"""Context passages:

{context}

Question:
{query}
"""

    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    try:
        stream = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=800,
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        yield f"\n\nGroq Error\n\n{type(e).__name__}: {e}"
        return

    sources = ", ".join(sorted({chunk.doc_title for chunk, _ in retrieved}))
    yield f"\n\n**Sources consulted:** {sources}"


def generate_answer(
    query: str,
    retrieved: List[Tuple[Chunk, float]],
    mode: str = "extractive",
    min_confidence: float = MIN_CONFIDENCE,
) -> str:

    if mode == "llm":
        return llm_answer(
            query,
            retrieved,
            min_confidence=min_confidence,
        )

    return extractive_answer(
        query,
        retrieved,
        min_confidence=min_confidence,
    )
