import os
import io
import json
import time
from pathlib import Path
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv

# PDF extraction
import fitz  # PyMuPDF

# Embeddings
from sentence_transformers import SentenceTransformer

# FAISS
import faiss
import numpy as np

# Hugging Face
from huggingface_hub import InferenceClient, login

# Optional local transformers (only used if user picks local mode)
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# --------------------------
# Config & environment
# --------------------------
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K_DEFAULT = int(os.getenv("TOP_K", 3))
HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "ibm-granite/granite-vision-3.3-2b-instruct")

# local storage paths
FAISS_INDEX_PATH = Path("faiss.index")
METADATA_PATH = Path("metadata.json")

# create chunks dir
CHUNKS_DIR = Path("chunks")
CHUNKS_DIR.mkdir(exist_ok=True)

# --------------------------
# Streamlit page config
# --------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("StudyMate — AI Academic Assistant")
st.caption("Upload PDFs → semantic search (FAISS) → grounded answers (IBM Granite via Hugging Face).")

# --------------------------
# Session state
# --------------------------
if "embed_model" not in st.session_state:
    st.session_state.embed_model = None
if "index" not in st.session_state:
    st.session_state.index = None
if "metadata" not in st.session_state:
    st.session_state.metadata = []
if "hf_client" not in st.session_state:
    st.session_state.hf_client = None
if "local_llm" not in st.session_state:
    st.session_state.local_llm = {"tokenizer": None, "model": None, "device": None}
if "history" not in st.session_state:
    st.session_state.history = []  # each item: {"time","question","answer","references"}

# --------------------------
# Utilities: PDF extraction + chunking
# --------------------------
def extract_pages_from_pdf_bytes(pdf_bytes: bytes) -> List[Dict]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for pno in range(len(doc)):
        text = doc[pno].get_text("text")
        # normalize whitespace, remove repeated headers/footers heuristic (basic)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        clean = "\n".join(lines)
        pages.append({"page_no": pno + 1, "text": clean})
    return pages

def chunk_text_by_words(text: str, words_per_chunk: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    tokens = text.split()
    if not tokens:
        return []
    chunks = []
    i = 0
    n = len(tokens)
    while i < n:
        end = min(i + words_per_chunk, n)
        chunk = " ".join(tokens[i:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        i = max(end - overlap, end - overlap)
    return chunks

# --------------------------
# Embedding model + FAISS helpers
# --------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model(name: str = EMBEDDING_MODEL):
    return SentenceTransformer(name)

def init_faiss_index(dim: int):
    # IndexFlatIP with normalized vectors => cosine similarity
    return faiss.IndexFlatIP(dim)

def load_or_create_index():
    if st.session_state.index is not None:
        return
    model = load_embedding_model()
    st.session_state.embed_model = model
    dim = model.get_sentence_embedding_dimension()
    if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
        try:
            idx = faiss.read_index(str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            st.session_state.index = idx
            st.session_state.metadata = metadata
            st.info(f"Loaded FAISS index with {len(metadata)} chunks")
        except Exception as e:
            st.warning(f"Failed to load index from disk: {e}. Creating new index.")
            st.session_state.index = init_faiss_index(dim)
            st.session_state.metadata = []
    else:
        st.session_state.index = init_faiss_index(dim)
        st.session_state.metadata = []

def save_index():
    if st.session_state.index is None:
        return
    faiss.write_index(st.session_state.index, str(FAISS_INDEX_PATH))
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(st.session_state.metadata, f, ensure_ascii=False, indent=2)

def add_chunks_to_index(chunks_info: List[Dict]) -> int:
    """
    chunks_info: list of dicts {"source": filename, "page": page_no, "text": chunk_text}
    returns: number added
    """
    if not chunks_info:
        return 0
    model = st.session_state.embed_model
    texts = [c["text"] for c in chunks_info]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(embeddings)
    st.session_state.index.add(embeddings)
    base = len(st.session_state.metadata)
    for i, c in enumerate(chunks_info):
        rec = {"id": base + i, "source": c["source"], "page": c["page"], "text": c["text"]}
        st.session_state.metadata.append(rec)
    save_index()
    return len(chunks_info)

# --------------------------
# Retrieval & prompt building
# --------------------------
def retrieve_top_k(query: str, k: int = TOP_K_DEFAULT) -> List[Dict]:
    q_emb = st.session_state.embed_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = st.session_state.index.search(q_emb, k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(st.session_state.metadata):
            continue
        meta = st.session_state.metadata[idx]
        hits.append({"score": float(score), "source": meta["source"], "page": meta["page"], "text": meta["text"]})
    return hits

def build_prompt(question: str, hits: List[Dict]) -> str:
    """
    Create a concise prompt that instructs the model to answer from provided context and cite [1],[2]...
    We'll pass this as the user/system prompt depending on API.
    """
    ctx_blocks = []
    for i, h in enumerate(hits, 1):
        snippet = h["text"]
        if len(snippet) > 2000:
            snippet = snippet[:2000] + "..."
        ctx_blocks.append(f"[{i}] {h['source']} (page {h['page']})\n{snippet}")
    context = "\n\n---\n\n".join(ctx_blocks)
    prompt = (
        "System: You are StudyMate — an academic assistant. Answer strictly using the provided context. "
        "Cite bracketed references (e.g., [1]) for any claims. If the context doesn't contain the answer, say you couldn't find a definitive answer and give cautious guidance.\n\n"
        f"Context:\n{context}\n\nUser question: {question}\n\n"
        "Answer (concise, academic, cite references used):"
    )
    return prompt

# --------------------------
# Hugging Face Inference API wrapper
# --------------------------
@st.cache_resource(show_spinner=False)
def init_hf_inference_client(token: str):
    if not token:
        return None
    try:
        login(token=token)  # optional: caches token for HF CLI usage
    except Exception:
        pass
    client = InferenceClient(token=token)
    return client

def generate_answer_via_hf_api(client: InferenceClient, model: str, prompt: str, max_new_tokens: int = 300, temperature: float = 0.5):
    """
    Uses the Hugging Face InferenceClient text generation endpoint.
    The exact parameters accepted vary by model; we pass commonly supported ones.
    """
    if client is None:
        return {"error": "HF token not configured"}, None
    try:
        # text_generation inference API
        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature, "return_full_text": False},
        }
        # InferenceClient has text_generation method in newer versions; fallback to client.text_generation
        if hasattr(client, "text_generation"):
            res = client.text_generation(model=model, **payload)
            # res may be an object or dict
            if isinstance(res, dict):
                # common key
                gen = res.get("generated_text") or res.get("text") or res.get("results", [{}])[0].get("generated_text", "")
            else:
                gen = getattr(res, "generated_text", str(res))
        else:
            # fallback: generic inference
            res = client(model=model, inputs=prompt, parameters=payload["parameters"])
            # res could be a dict with 'generated_text' or list of results
            if isinstance(res, dict):
                gen = res.get("generated_text") or res.get("text") or ""
            elif isinstance(res, list) and res and isinstance(res[0], dict):
                gen = res[0].get("generated_text") or res[0].get("text") or ""
            else:
                gen = str(res)
        return None, gen
    except Exception as e:
        return {"error": "HF inference error", "details": str(e)}, None

# --------------------------
# Local transformers inference (optional)
# --------------------------
def init_local_llm(model_name: str):
    if not TRANSFORMERS_AVAILABLE:
        return None
    try:
        # Large models need device_map="auto" & accelerate / bitsandbytes; this is a naive attempt.
        # This will probably OOM for 8B models on desktop GPUs — only try if you know you have the hardware.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)
        model.eval()
        st.session_state.local_llm = {"tokenizer": tokenizer, "model": model, "device": device}
        return st.session_state.local_llm
    except Exception as e:
        st.warning(f"Failed to load local LLM: {e}")
        return None

def generate_answer_local(model_info, prompt: str, max_new_tokens: int = 300, temperature: float = 0.5):
    tokenizer = model_info["tokenizer"]
    model = model_info["model"]
    device = model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text

# --------------------------
# UI Layout
# --------------------------
# Left: Settings and upload; Right: Q&A UI
left_col, right_col = st.columns([1, 2])

with left_col:
    st.header("Settings & Initialization")
    st.write("Hugging Face model:", HF_MODEL_NAME)
    llm_mode = st.radio("LLM mode", options=["hf_api (recommended)", "local (GPU required)"])
    top_k = st.number_input("Top-k retrieved chunks", min_value=1, max_value=10, value=TOP_K_DEFAULT)
    max_tokens = st.number_input("Max new tokens (LLM)", min_value=64, max_value=1024, value=300)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5)

    if st.button("(Re)initialize embedding model & index"):
        load_or_create_index()
        st.success("Embedding model and FAISS index ready.")

    # Show index stats
    load_or_create_index()
    st.write("Indexed chunks:", len(st.session_state.metadata))
    if st.button("Save index to disk"):
        save_index()
        st.success("Saved FAISS index & metadata to disk.")

    st.markdown("---")
    st.write("Hugging Face token loaded from `.env`." if HF_TOKEN else "No Hugging Face token found in environment.")

    if llm_mode == "hf_api":
        if HF_TOKEN:
            if st.session_state.hf_client is None:
                try:
                    st.session_state.hf_client = init_hf_inference_client(HF_TOKEN)
                    st.success("Hugging Face Inference client ready.")
                except Exception as e:
                    st.error(f"Failed to init HF client: {e}")
        else:
            st.warning("HF token missing — put HUGGINGFACE_TOKEN in .env and reload.")
    else:
        if not TRANSFORMERS_AVAILABLE:
            st.warning("transformers/torch not available in environment; local mode won't work.")
        else:
            if st.button("Load local LLM (may use lots of memory)"):
                with st.spinner("Loading local model (this may take a long time and require lots of RAM/GPU)..."):
                    model_info = init_local_llm(HF_MODEL_NAME)
                    if model_info:
                        st.success("Local LLM loaded (if hardware permitted).")

with right_col:
    st.header("Upload PDFs")
    uploaded = st.file_uploader("Drag & drop PDFs (multi)", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        load_or_create_index()
        total_added = 0
        prog = st.progress(0)
        for i, f in enumerate(uploaded):
            data = f.read()
            pages = extract_pages_from_pdf_bytes(data)
            chunks_to_add = []
            for p in pages:
                page_chunks = chunk_text_by_words(p["text"], words_per_chunk=CHUNK_WORDS, overlap=CHUNK_OVERLAP)
                for ch in page_chunks:
                    chunks_to_add.append({"source": f.name, "page": p["page_no"], "text": ch})
            added = add_chunks_to_index(chunks_to_add)
            total_added += added
            prog.progress(int((i+1)/len(uploaded)*100))
            st.write(f"Indexed {added} chunks from {f.name}")
        st.success(f"Done: total {total_added} chunks added.")
        st.experimental_rerun()

    st.markdown("---")
    st.header("Ask a question")
    question = st.text_area("Enter your question about the uploaded documents", height=140)
    ask_btn = st.button("Ask StudyMate")

    if ask_btn:
        if not question.strip():
            st.warning("Please enter a question.")
        elif len(st.session_state.metadata) == 0:
            st.warning("No documents indexed — upload PDFs first.")
        else:
            with st.spinner("Retrieving relevant chunks..."):
                hits = retrieve_top_k(question, k=top_k)
            if not hits:
                st.info("No relevant content found.")
            else:
                st.markdown("**Top retrieved snippets**")
                for i, h in enumerate(hits, 1):
                    st.write(f"[{i}] {h['source']} — page {h['page']} — score {h['score']:.4f}")
                    st.caption(h['text'][:400] + ("..." if len(h['text']) > 400 else ""))

                # Build prompt and call LLM
                prompt = build_prompt(question, hits)

                # Choose generation path
                if llm_mode == "hf_api":
                    err, gen = generate_answer_via_hf_api(st.session_state.hf_client, HF_MODEL_NAME, prompt, max_new_tokens=max_tokens, temperature=temperature)
                    if err:
                        st.error("Generation error: " + json.dumps(err))
                        answer_text = "Error generating answer."
                    else:
                        answer_text = gen.strip()
                else:
                    model_info = st.session_state.local_llm
                    if model_info["model"] is None:
                        st.error("Local model not loaded. Press 'Load local LLM' first (left panel).")
                        answer_text = "Local model not ready."
                    else:
                        answer_text = generate_answer_local(model_info, prompt, max_new_tokens=max_tokens, temperature=temperature)

                st.markdown("### Answer")
                st.write(answer_text)

                st.markdown("### Referenced paragraphs (expand to read)")
                for i, h in enumerate(hits, 1):
                    with st.expander(f"[{i}] {h['source']} (page {h['page']}) — score {h['score']:.4f}"):
                        st.write(h["text"])

                # Save to session history
                st.session_state.history.insert(0, {"time": time.ctime(), "question": question, "answer": answer_text, "references": hits})
                if len(st.session_state.history) > 500:
                    st.session_state.history = st.session_state.history[:500]

    st.markdown("---")
    st.header("Session history")
    if st.session_state.history:
        for item in st.session_state.history:
            st.markdown(f"**Q:** {item['question']}")
            st.write(f"**A:** {item['answer']}")
            refs = ", ".join([f"{r['source']} (p{r['page']})" for r in item['references'][:3]])
            st.caption(f"Refs: {refs} • {item['time']}")
            st.markdown("---")

        if st.button("Download Q&A history (.txt)"):
            lines = [f"StudyMate session - {time.ctime()}\n\n"]
            for it in st.session_state.history:
                lines.append("Q: " + it["question"] + "\n")
                lines.append("A: " + it["answer"] + "\n")
                lines.append("References:\n")
                for r in it["references"]:
                    lines.append(f"- {r['source']} (page {r['page']})\n")
                lines.append("\n\n")
            st.download_button("Download", data="".join(lines), file_name=f"studymate_history_{int(time.time())}.txt")

st.caption("StudyMate — PyMuPDF → SentenceTransformers → FAISS → IBM Granite (Hugging Face).")
