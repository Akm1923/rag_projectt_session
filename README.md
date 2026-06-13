# RAG Document Chatbot 🤖📄

A modular **Retrieval-Augmented Generation (RAG)** chatbot built with LangChain, Streamlit, HuggingFace embeddings, and the Groq LLM API. Upload a PDF, get it chunked and embedded locally, then chat with it — answers are **strictly grounded** in the document.

> **If the answer isn't in the uploaded document, the model replies with the exact string `Not found in document`.** No hallucinations.

---

## 🧠 The "Attention Is All You Need" Connection

This project is built directly on the ideas from **Vaswani et al. (2017), ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)** — the paper that introduced the **Transformer** architecture and changed modern NLP forever.

| Paper Concept | How it's used here |
|---|---|
| **Self-attention** (Scaled Dot-Product Attention) | The underlying mechanism of the `BAAI/bge-m3` embedding model — a Transformer-encoder stack that produces dense vector representations by letting every token attend to every other token in a chunk. |
| **Encoder stack** (6 layers in the original) | The `BAAI/bge-m3` model uses a deep encoder stack (24 layers) to map each chunk into a single 1024-dim vector. |
| **Query / Key / Value projections** | When you ask a question, the retriever encodes the question into a **query** vector and finds the chunks whose **key** vectors have the highest dot-product similarity. |
| **Positional encodings** | The embedding model respects word order, so "the cat sat on the mat" embeds differently than "the mat sat on the cat" — exactly what the paper's sinusoidal encodings enabled. |
| **Multi-head attention** | BGE-M3 uses 24 attention heads, so each chunk is represented along 24 different "subspace" views simultaneously. |
| **No recurrence, no convolutions** | Retrieval is a pure parallel similarity search over FAISS — the same compute pattern the paper argued for. |

In short: the **R** in RAG is just self-attention over your document chunks. Without Attention Is All You Need, none of this would be practical to run on a laptop.

---

## ✨ Features

- 🔒 **Strict grounding** — refuses to answer beyond the document
- 🧱 **Modern LangChain** — uses `create_retrieval_chain` + `create_stuff_documents_chain` (no legacy `RetrievalQA`)
- 🧠 **Local embeddings** — `BAAI/bge-m3` runs on CPU via HuggingFace
- ⚡ **Groq LLM** — `openai/gpt-oss-safeguard-20b` with a documented fallback to `llama3-8b-8192`
- 💾 **One-shot processing** — PDF is parsed, chunked, and embedded only once per session via `st.session_state`
- 🪶 **CPU-only** — no GPU required for the embedding step

---

## 📂 Project Structure

```
rag_project/
├── .env                  # API keys (GROQ_API_KEY, HF_TOKEN)
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                # Streamlit entry point
├── assets/               # Screenshots used in this README
└── src/
    ├── __init__.py
    ├── config.py             # .env validation + model selection
    ├── document_processor.py # PyPDFLoader + RecursiveCharacterTextSplitter
    ├── vector_store.py       # HuggingFace BGE-M3 + FAISS
    └── llm_pipeline.py       # ChatGroq + LCEL retrieval chain
```

---

## 🖼️ Screenshots

| Upload + Processing | Chat in action | Strict "Not found" reply |
|---|---|---|
| ![Upload](assets/Screenshot%202026-06-13%20174113.png) | ![Chat](assets/Screenshot%202026-06-13%20174126.png) | ![Refusal](assets/Screenshot%202026-06-13%20174203.png) |

---

## 🚀 Quick Start

### 1. Clone & enter

```bash
cd rag_project
```

### 2. Create a virtual environment (recommended)

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API keys to `.env`

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here

# Optional — use the fallback model if the primary isn't on your tier
GROQ_USE_FALLBACK=false
```

### 5. Run

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🧩 How It Works

1. **Upload** — Streamlit's `st.file_uploader` accepts a PDF, written to a temp file.
2. **Parse & chunk** — `PyPDFLoader` reads pages; `RecursiveCharacterTextSplitter`
   splits into 1000-char chunks with 200-char overlap.
3. **Embed & index** — `BAAI/bge-m3` encodes each chunk to a 1024-dim vector
   and stores it in a local FAISS index. This happens **once per session**.
4. **Retrieve** — On every question, the same model embeds the question and
   FAISS returns the top-k most similar chunks (cosine similarity via
   normalized dot product).
5. **Answer** — A grounded system prompt + LCEL `create_stuff_documents_chain`
   stuffs the retrieved chunks into the Groq LLM's context window. The model
   is *forbidden* to use anything outside that context.

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (LCEL) |
| Embeddings | `BAAI/bge-m3` via `langchain-huggingface` |
| Vector store | FAISS (CPU) |
| Document loader | `pypdf` (`PyPDFLoader`) |
| LLM | Groq `openai/gpt-oss-safeguard-20b` (fallback: `llama3-8b-8192`) |

---

## ⚙️ Configuration

Set `GROQ_USE_FALLBACK=true` in `.env` to use `llama3-8b-8192` instead of the
primary `openai/gpt-oss-safeguard-20b` (e.g. if your Groq tier doesn't have
access to the safeguard model).

```env
GROQ_API_KEY=...
HF_TOKEN=...
GROQ_USE_FALLBACK=true   # optional
```

---

## 🧯 Troubleshooting

**`ModuleNotFoundError: No module named 'torchvision'`** during startup
- This is harmless noise from Streamlit's file-watcher walking through
  `transformers`. Disable the watcher:
  ```toml
  # .streamlit/config.toml
  [server]
  fileWatcherType = "none"
  ```

**`streamlit` not recognized**
- Use `python -m streamlit run app.py` instead, or activate your venv first.

**First run is slow**
- `BAAI/bge-m3` (~2.3 GB) downloads on first use. Subsequent runs hit the
  HuggingFace cache and are fast.

**`create_rag_chain` not found**
- You have the `langchain 1.x` packages installed. The chain helpers were
  moved into `langchain-classic`. This repo's `requirements.txt` pins
  `langchain-classic` to pull them in.

---

## 📚 References

- Vaswani et al., **["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)**, NeurIPS 2017.
- [LangChain docs — `create_retrieval_chain`](https://python.langchain.com/api_reference/langchain/chains/langchain.chains.retrieval.create_retrieval_chain.html)
- [BAAI/bge-m3 on HuggingFace](https://huggingface.co/BAAI/bge-m3)
- [Groq Cloud console](https://console.groq.com/)

---

## 📝 License

MIT — do whatever you like, but please cite "Attention Is All You Need" if you
build on this.
