# PDF Chatbot using RAG

A beginner-friendly Retrieval-Augmented Generation (RAG) application. Upload a PDF, ask questions, retrieve relevant passages, and generate an answer grounded in those passages.

## Tech stack
- Python
- Streamlit (web interface)
- Ollama (local language model and embeddings)
- NumPy (cosine similarity)
- pypdf (PDF text extraction)

## Requirements
- Python 3.10+
- Ollama installed and running
- Recommended models:
  - Chat: `qwen3.5:4b`
  - Embeddings: `nomic-embed-text`

## Run on Windows (PowerShell)

1. Open this project folder in VS Code.
2. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install packages:

```powershell
pip install -r requirements.txt
```

4. In a separate terminal, start Ollama and download the embedding model:

```powershell
ollama pull nomic-embed-text
```

The chat model used by the app is `qwen3.5:4b`. If it is not installed:

```powershell
ollama pull qwen3.5:4b
```

5. Run the app:

```powershell
streamlit run app.py
```

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## How it works
1. User uploads a PDF.
2. pypdf extracts its text.
3. Text is split into overlapping chunks.
4. Ollama converts each chunk into an embedding vector.
5. The question is embedded in the same vector space.
6. Cosine similarity selects the three most relevant chunks.
7. The local chat model generates an answer using the retrieved context.

## Notes
- This is a simple educational prototype, not a production document-search system.
- Scanned/image-only PDFs need OCR; this version works best with selectable text.
- Answers depend on the quality of the uploaded PDF and retrieved passages.
