# Cartoon Network RAG Knowledge Assistant

CS382 Final Project — Tithnisa Chap, Paragon International University

## Project Overview

This is a Retrieval-Augmented Generation (RAG) system that answers questions about
Cartoon Network shows and characters. Instead of relying only on a language model's
internal knowledge, the application retrieves relevant passages from a collection of
Cartoon Network documents and uses those passages to generate grounded answers.

The project demonstrates the complete RAG pipeline:

- Document ingestion
- Text chunking
- Embedding generation
- Vector similarity retrieval
- Answer generation
- Source attribution

For the full evaluation write-up (test queries, scores, discussion), see
[rag/EVALUATUON.md](rag/EVALUATUON.md).

---

## Features

- Semantic search using sentence embeddings
- Retrieval of relevant document chunks
- Extractive answer mode (no API key required)
- LLM answer mode using an external language model
- Source citations for transparency
- Confidence threshold to reduce hallucinations
- Streamlit web interface
- Sidebar upload of extra `.txt` documents, indexed live for the current session

---

## Dataset

The knowledge base contains 21 Cartoon Network-related documents covering shows,
characters, and franchise information, e.g. Ben 10, Adventure Time, The Powerpuff
Girls, Courage the Cowardly Dog, Dexter's Laboratory, Regular Show.

Documents were collected from publicly available sources and converted into text
format for indexing (`data/cartoon_network_docs/`).

---

## Project Structure

```
final_project_starter/
├── app.py                        # Streamlit interface
├── requirements.txt
├── data/
│   ├── cartoon_network_docs/     # main knowledge base (21 documents)
│   └── sample_docs/              # original starter sample docs
└── rag/
    ├── ingest.py                 # load + chunk documents
    ├── embed_store.py            # sentence-embedding vectorization + similarity search
    ├── generate.py               # turn retrieved chunks into an answer (extractive / LLM)
    ├── README.md                 # module-level documentation
    └── EVALUATUON.md             # evaluation write-up (test queries, scores, discussion)
```

---

## System Architecture

### 1. Document Ingestion

Documents are loaded from the dataset folder and cleaned before indexing.

### 2. Chunking

Each document is split into smaller chunks to improve retrieval accuracy.

### 3. Embedding Generation

The system uses `sentence-transformers/all-MiniLM-L6-v2` to convert document chunks
into vector embeddings.

### 4. Retrieval

When a user submits a question:

1. The query is embedded.
2. Cosine similarity is computed.
3. Top-k relevant chunks are retrieved.

### 5. Answer Generation

Two answer modes are available:

- **Extractive Mode** — returns a concise answer directly from the highest-scoring
  retrieved chunk. Requires no API key.
- **LLM Mode** — retrieved chunks are provided as context to a language model, which
  generates a grounded response while citing sources.

### Architecture Flow

```text
Documents
    ↓
Cleaning
    ↓
Chunking
    ↓
Embeddings
    ↓
Vector Index
    ↓
User Query
    ↓
Query Embedding
    ↓
Similarity Search
    ↓
Top-k Chunks
    ↓
Answer Generation
    ↓
Response + Sources
```

---

## Technologies Used

- Python
- Streamlit
- Sentence Transformers
- NumPy
- Groq API (LLM Mode)

---

## Setup

### Clone Repository

```bash
git clone https://github.com/tithnisachap/CS382-Final-Project.git
cd CS382-Final-Project
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure API Key (Optional, for LLM Mode)

PowerShell:

```powershell
$env:GROQ_API_KEY="your_api_key"
```

Linux/macOS:

```bash
export GROQ_API_KEY="your_api_key"
```

### Run the Application

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

---

## Usage

1. Start the application.
2. (Optional) Upload extra `.txt` documents from the sidebar to add them to the index for this session.
3. Enter a question about Cartoon Network content.
4. Choose either Extractive Mode or LLM Mode.
5. View the generated answer and cited sources.

---

## Design Decisions

- **SentenceTransformer Embeddings** — the MiniLM embedding model was chosen because
  it provides good semantic retrieval performance while remaining lightweight enough
  for local execution.
- **Confidence Threshold** — a minimum similarity threshold (0.35) is used to prevent
  the system from answering questions when retrieved context is weak.
- **Source Attribution** — document titles are displayed alongside generated answers
  to improve transparency and trustworthiness.

---

## Known Limitations

- The system uses an in-memory vector index and does not persist embeddings to a
  database. Uploaded documents follow the same rule — they're indexed for the
  running session only and are lost on restart.
- The dataset is limited to the 21 Cartoon Network documents included in the project.
- Retrieval quality depends on chunk size and document quality.
- Confidence threshold (0.35) was chosen empirically and was not formally optimized.
- Some Wikipedia citation artifacts may remain after cleaning.
- LLM mode depends on external API (Groq) availability.

---

## Future Improvements

- Larger dataset
- FAISS or ChromaDB integration
- Hybrid retrieval (keyword + semantic search)
- Automatic evaluation metrics
- Improved citation handling
- Conversation memory

---

## Evaluation

See [rag/EVALUATUON.md](rag/EVALUATUON.md) for 10 test queries, similarity scores,
and a discussion of what worked and what didn't.

---

## Author

Tithnisa Chap — CS382 Final Project — Paragon International University
