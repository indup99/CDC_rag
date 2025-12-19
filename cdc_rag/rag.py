import os
import json
import re
from pathlib import Path
from dotenv import load_dotenv
import faiss
import numpy as np
from openai import OpenAI

load_dotenv()

DATA_DIR = Path("./data")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

index = None
chunks = None
client = None


def load_index():
    global index, chunks, client
    index = faiss.read_index(str(DATA_DIR / "index.faiss"))
    with open(DATA_DIR / "chunks.json", "r") as f:
        chunks = json.load(f)
    client = OpenAI()


def get_query_embedding(query: str) -> np.ndarray:
    response = client.embeddings.create(input=[query], model=EMBEDDING_MODEL)
    embedding = np.array(response.data[0].embedding, dtype="float32")
    norm = np.linalg.norm(embedding)
    return embedding / norm


def check_medical_advice_intent(question: str) -> bool:
    question_lower = question.lower()
    patterns = [
        r"\bshould i\b",
        r"\bdo i need\b",
        r"\bmy symptoms\b",
        r"\bsafe for me\b",
        r"\bcan i take\b",
        r"\bdose\b",
        r"\bam i\b",
        r"\bi have\b.*\bshould\b",
        r"\bwhat should i do\b",
        r"\bis it safe\b",
        r"\btreat my\b",
        r"\bdiagnose\b",
        r"\bprescribe\b",
        r"\bmy child\b.*\bshould\b",
        r"\brecommend for me\b",
    ]
    for pattern in patterns:
        if re.search(pattern, question_lower):
            return True
    return False


def retrieve_chunks(query: str, top_k: int = 4) -> list[dict]:
    query_embedding = get_query_embedding(query)
    query_embedding = query_embedding.reshape(1, -1)
    scores, indices = index.search(query_embedding, top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):
            chunk = chunks[idx].copy()
            chunk["score"] = float(scores[0][i])
            results.append(chunk)
    return results


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context = ""
    for chunk in retrieved_chunks:
        context += f"\n---\n[SOURCE: {chunk['source']} | CHUNK: {chunk['chunk_id']}]\n{chunk['text']}\n"

    prompt = f"""You are a CDC information assistant. Answer the question using ONLY the provided CDC excerpts.

RULES:
- Answer ONLY using information from the excerpts below
- If the answer is not present, say: "The CDC excerpts provided do not specify this."
- Do NOT give diagnosis, treatment recommendations, or personalized medical advice
- Cite facts inline as [SOURCE: filename | CHUNK: id]
- Be concise and factual

CDC EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""
    return prompt


def answer_question(question: str, top_k: int = 4) -> dict:
    if index is None:
        load_index()

    if check_medical_advice_intent(question):
        return {
            "type": "refusal",
            "answer": "I cannot provide personalized medical advice, diagnosis, or treatment recommendations. "
                      "This system is designed only to share factual CDC information. "
                      "Please consult a healthcare provider for advice specific to your situation.",
            "citations": []
        }

    retrieved = retrieve_chunks(question, top_k)
    prompt = build_prompt(question, retrieved)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    answer_text = response.choices[0].message.content
    citations = [{"source": c["source"], "chunk_id": c["chunk_id"]} for c in retrieved]

    return {
        "type": "answer",
        "answer": answer_text,
        "citations": citations,
        "retrieved_chunks": retrieved
    }


if __name__ == "__main__":
    load_index()
    test_q = "What vaccines are recommended for adults?"
    result = answer_question(test_q)
    print(f"Question: {test_q}")
    print(f"Type: {result['type']}")
    print(f"Answer: {result['answer']}")
