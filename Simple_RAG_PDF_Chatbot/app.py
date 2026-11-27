import os
import requests
import streamlit as st
import numpy as np
from pypdf import PdfReader

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"

st.set_page_config(page_title="PDF Chatbot - RAG", page_icon="📚")
st.title("📚 Chat with your PDF")
st.caption("A simple Retrieval-Augmented Generation (RAG) project using Ollama.")

def ollama_embed(text):
    r = requests.post(f"{OLLAMA_URL}/api/embeddings",
                      json={"model": EMBED_MODEL, "prompt": text}, timeout=120)
    r.raise_for_status()
    return np.array(r.json()["embedding"], dtype=np.float32)

def split_text(text, chunk_size=700, overlap=100):
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def retrieve(question, chunks, vectors, top_k=3):
    q = ollama_embed(question)
    q = q / (np.linalg.norm(q) + 1e-10)
    scores = vectors @ q
    indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in indices]

def generate_answer(question, context):
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say: "I couldn't find this in the uploaded PDF."
Keep the answer clear and concise.

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""
    r = requests.post(f"{OLLAMA_URL}/api/generate",
                      json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
                      timeout=240)
    r.raise_for_status()
    return r.json()["response"]

if "chunks" not in st.session_state:
    st.session_state.chunks = []
    st.session_state.vectors = None

with st.sidebar:
    st.header("1. Upload document")
    pdf = st.file_uploader("Choose a PDF file", type=["pdf"])
    if st.button("Process PDF", type="primary", disabled=pdf is None):
        try:
            with st.spinner("Reading, splitting and indexing your PDF..."):
                text = read_pdf(pdf)
                if not text.strip():
                    st.error("No selectable text found. Try a text-based PDF.")
                else:
                    chunks = split_text(text)
                    vectors = np.vstack([ollama_embed(c) for c in chunks])
                    vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
                    st.session_state.chunks = chunks
                    st.session_state.vectors = vectors
                    st.success(f"Indexed {len(chunks)} text chunks.")
        except requests.exceptions.ConnectionError:
            st.error("Ollama is not running. Open Ollama and try again.")
        except Exception as e:
            st.error(f"Could not process PDF: {e}")

st.header("2. Ask a question")
if st.session_state.vectors is None:
    st.info("Upload a PDF in the sidebar and click **Process PDF** first.")
else:
    question = st.text_input("Enter your question about the PDF")
    if st.button("Get Answer", disabled=not question.strip()):
        try:
            with st.spinner("Finding relevant text and generating an answer..."):
                passages = retrieve(question, st.session_state.chunks, st.session_state.vectors)
                answer = generate_answer(question, "\n\n".join(passages))
            st.subheader("Answer")
            st.write(answer)
            with st.expander("View retrieved context"):
                for i, p in enumerate(passages, 1):
                    st.markdown(f"**Passage {i}**")
                    st.write(p)
        except requests.exceptions.ConnectionError:
            st.error("Ollama is not running. Start Ollama and try again.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.divider()
st.caption("Tech: Python • Streamlit • Ollama • Embeddings • Cosine Similarity • RAG")
