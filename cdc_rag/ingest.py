import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
import faiss
import numpy as np
from openai import OpenAI

load_dotenv()

DOCS_DIR = Path("./cdc_docs")
DATA_DIR = Path("./data")
CHUNK_SIZE = 2500
CHUNK_OVERLAP = 300
EMBEDDING_MODEL = "text-embedding-3-small"


def check_prerequisites():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found. Set it in .env file.")
        sys.exit(1)
    if not DOCS_DIR.exists() or not list(DOCS_DIR.glob("*.pdf")):
        print(f"ERROR: No PDF files found in {DOCS_DIR}")
        sys.exit(1)


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


def get_embeddings(texts: list[str], client: OpenAI) -> np.ndarray:
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings, dtype="float32")


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / norms


def main():
    check_prerequisites()
    DATA_DIR.mkdir(exist_ok=True)

    client = OpenAI()
    pdf_files = list(DOCS_DIR.glob("*.pdf"))

    all_chunks = []
    chunk_metadata = []
    chunk_id = 0

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)

        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_metadata.append({
                "chunk_id": chunk_id,
                "source": pdf_path.name,
                "text": chunk
            })
            chunk_id += 1

    print(f"Embedding {len(all_chunks)} chunks...")
    batch_size = 100
    all_embeddings = []

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        embeddings = get_embeddings(batch, client)
        all_embeddings.append(embeddings)

    embeddings_array = np.vstack(all_embeddings)
    embeddings_normalized = normalize_embeddings(embeddings_array)

    dimension = embeddings_normalized.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_normalized)

    faiss.write_index(index, str(DATA_DIR / "index.faiss"))

    with open(DATA_DIR / "chunks.json", "w") as f:
        json.dump(chunk_metadata, f, indent=2)

    print(f"\n=== Ingestion Complete ===")
    print(f"Documents processed: {len(pdf_files)}")
    print(f"Chunks created: {len(all_chunks)}")
    print(f"Index saved to: {DATA_DIR / 'index.faiss'}")
    print(f"Metadata saved to: {DATA_DIR / 'chunks.json'}")


if __name__ == "__main__":
    main()
