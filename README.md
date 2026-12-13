<p align="center">
  <img src="./assets/banner.svg" width="100%" alt="RAG Pipeline" />
</p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Modular_RAG-1C3C3C?style=flat)](https://www.langchain.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-3.4-06B6D4?style=flat&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

</div>

A full-stack, modular **Retrieval-Augmented Generation (RAG)** system combining a FastAPI + FAISS retrieval/generation backend with an interactive React + Tailwind CSS chat interface.

---

## Architecture Overview

```text
┌─────────────────────┐        HTTP (JSON)        ┌──────────────────────────────────────┐
│   React Chat UI     │ ────────────────────────► │           FastAPI Backend            │
│   (rag-chat-ui)     │ ◄──────────────────────── │           (RAG-Pipeline)             │
└─────────────────────┘                           │                                      │
                                                  │  1. Retrieval (FAISS + MiniLM-L6-v2) │
                                                  │  2. Score Filtering (score > 0.5)    │
                                                  │  3. Multi-Provider LLM Generation    │
                                                  │     (Together / Gemini / Ollama / HF)│
                                                  └──────────────────────────────────────┘
```

---

## Key Features

- **Normalized Vector Retrieval (`retrieval.py`):**
  - Uses `sentence-transformers/all-MiniLM-L6-v2` wrapped in `NormalizedHuggingFaceEmbeddings` for L2-normalized cosine similarity search in **FAISS**.
  - Splits `.txt` documents with `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=200`) and extracts structured metadata (`title`, normalized `date`) from filenames.
- **Multi-Provider LLM Generation (`generation/`):**
  - Unified `Generation` factory routing by model name to **Together AI** (`meta-llama/...`), **Google Gemini** (`gemini...`), **Ollama** (`ollama...`), or **HuggingFace** backends with optional conversation history.
- **Relevance Thresholding:**
  - Filters retrieved chunks by similarity score (`> 0.5`) before constructing the prompt context to reduce irrelevant context injection.
- **Interactive Web UI (`rag-chat-ui/`):**
  - React 19 + Tailwind CSS chat frontend for querying the `/generate` endpoint.

---

## API Endpoints

| Method | Endpoint | Request Body | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/retrieve` | `{ "query": "...", "top_k": 3 }` | Returns the top-k matching document chunks and similarity scores. |
| `POST` | `/generate` | `{ "query": "...", "top_k": 5 }` | Retrieves relevant chunks, filters by score `> 0.5`, and generates a grounded LLM response. |

---

## Project Structure

```text
RAG-Pipeline/
├── RAG-Pipeline/                 # FastAPI backend
│   ├── main.py                   # FastAPI app, CORS, /retrieve & /generate routes
│   ├── retrieval.py              # Text cleaning, chunking, FAISS index & normalized embeddings
│   ├── generation/               # Modular LLM provider adapters
│   │   ├── generation.py         # Provider factory (Together, Gemini, Ollama)
│   │   ├── together.py
│   │   ├── gemeni.py
│   │   ├── ollama.py
│   │   └── huggingface.py
│   ├── data/                     # Source .txt knowledge base documents
│   └── requirements.txt
└── rag-chat-ui/                  # React + Tailwind CSS frontend
    ├── src/
    │   ├── App.js
    │   └── Chat.js
    └── package.json
```

---

## Getting Started

### 1. Backend (FastAPI)

```bash
cd RAG-Pipeline
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Set your provider API key (e.g., `TOGETHER_API_KEY` or `GOOGLE_API_KEY` depending on the configured model in `main.py`), then start the API server:

```bash
python main.py
```

The API will be available at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).

### 2. Frontend (React)

```bash
cd rag-chat-ui
npm install
npm start
```

The chat UI will start on `http://localhost:3000`.
