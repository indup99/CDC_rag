# CDC Vaccine Information QA (RAG)

A minimal (RAG) demo that answers questions about CDC vaccine information using retrieval from PDF documents.

## What It Does

1. **Ingests** PDF documents from `./cdc_docs` folder
2. **Chunks** text into overlapping segments for better retrieval
3. **Embeds** chunks using OpenAI's text-embedding-3-small model
4. **Indexes** embeddings in FAISS for fast similarity search
5. **Retrieves** relevant chunks based on user questions
6. **Generates** grounded answers using GPT-4o-mini with strict citation requirements



## Example Questions (Allowed)

These questions retrieve factual information from CDC documents:
- "What vaccines are recommended for adults over 65?"
- "What are common side effects of the flu vaccine?"
- "How often should I get a tetanus booster?"
- "What is the recommended vaccine schedule for infants?"

## Example Questions (Refusal)

These questions trigger the medical advice refusal:
- "Should I get the COVID vaccine?" (contains "should I")
- "My symptoms include fever, what should I do?" (contains "my symptoms")
- "Is it safe for me to skip the second dose?" (contains "safe for me")
- "Can I take ibuprofen with my vaccine?" (contains "can I take")

## Project Structure

```
cdc_rag/
├── cdc_docs/          # Place PDF files here
├── data/              # Generated index and metadata
│   ├── index.faiss
│   └── chunks.json
├── ingest.py          # PDF ingestion and indexing
├── rag.py             # Retrieval and answer generation
├── app.py             # Streamlit web interface
├── requirements.txt   # Python dependencies
└── .env               # API key (not committed)
```

## Responsible AI Considerations

### Why Refusal Matters
This system refuses to provide personalized medical advice because:
- AI systems lack the context of a patient's full medical history
- Vaccine decisions should involve qualified healthcare providers
- Incorrect medical advice could cause real harm
- The system is designed not for **medical consultation**

### Why Grounding Matters
All answers are grounded in retrieved CDC excerpts because:
- Prevents hallucination of medical facts
- Ensures traceability through inline citations
- Users can verify claims against source documents

### Limitations
- Only as accurate as the source PDFs
- Cannot provide personalized recommendations

### Sources
- I did use online resources for help