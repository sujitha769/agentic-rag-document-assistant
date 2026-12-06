# 📄 Agentic RAG Document Assistant (Cloud & Local Private LLM)

A full-stack Retrieval-Augmented Generation (RAG) document assistant built with **Hybrid Search (ChromaDB + BM25)**, **Dual-Engine LLM Inference (Local Ollama Llama 3.2 & Google Gemini)**, **FastAPI**, and **Streamlit**, featuring **multi-PDF knowledge base management**, **exact page-level citations**, **similarity-threshold hallucination guardrails**, and **Ragas evaluation**.

## 🚀 Key Features
- **Dual Inference Engines (`rag_engine.py`):** Switch seamlessly between **100% Offline Local LLM (`Ollama - Llama 3.2`)** for complete enterprise data privacy and **Cloud LLM (`Google Gemini`)**.
- **Multi-PDF Knowledge Base & Lifecycle Management (`api.py` & `app.py`):**
  - Upload and query across multiple PDFs simultaneously.
  - **Duplicate Detection (`HTTP 409`):** Prevents accidental duplicate uploads with instant UI alerts.
  - **One-Click Deletion & Dynamic Index Rebuild (`DELETE /files/{filename}`):** Remove outdated policy documents from the sidebar and automatically rebuild isolated vector collections without stale data.
- **Per-Document Balanced Hybrid Search:** Combines dense vector retrieval (**ChromaDB** + `all-MiniLM-L6-v2`) with sparse keyword retrieval (**Rank-BM25**) via `EnsembleRetriever` (50/50 weighting) per document so large manuals never drown out smaller files.
- **Similarity Distance Guardrail & Grounded Citations:** Uses vector similarity distance thresholding (`< 1.35`) to block out-of-domain queries before LLM invocation and enforces strict `[Source: filename.pdf, Page X]` inline citations.
- **Metadata-Preserving Ingestion (`ingest.py`):** Uses `PyMuPDFLoader` and `RecursiveCharacterTextSplitter` (1000 chunk size, 200 overlap) to extract text while retaining exact filenames and 1-indexed page numbers.
- **Automated Evaluation (`evaluate.py`):** Benchmarked with **Ragas**, achieving **1.00 Faithfulness** and **0.93 Answer Relevancy**.

## 🛠️ Tech Stack
- **Orchestration & LLMs:** LangChain, Ollama (`llama3.2:1b`), Google Gemini (`gemini-3.5-flash-lite`), HuggingFace Embeddings (`all-MiniLM-L6-v2`)
- **Retrieval & Storage:** ChromaDB, Rank-BM25, PyMuPDF
- **Backend & Frontend:** FastAPI, Uvicorn, Streamlit
- **Evaluation:** Ragas

## ⚙️ How to Run Locally
1. **Clone the repository & activate virtual environment:**
   ```bash
   git clone https://github.com
   cd agentic-rag-document-assistant
   python -m venv venv
   venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Setup Local LLM (Recommended - 100% Free & Offline):**
   Install [Ollama](https://ollama.com) and pull the model:
   ```bash
   ollama pull llama3.2:1b
   ```
   *(Optional: For Cloud Gemini mode, create a `.env` file with `GOOGLE_API_KEY=your_api_key`)*
4. **Start FastAPI backend (Terminal 1):**
   ```bash
   uvicorn api:app --reload
   ```
5. **Start Streamlit frontend (Terminal 2):**
   ```bash
   streamlit run app.py
   ```
