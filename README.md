# 🧬 Personal Genome RAG Studio (Class 0 – Class 16)

A local, privacy-first **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI**, **FAISS**, and **Hugging Face Transformers**. It stores a person's educational journey from Pre-Primary (KG) through Undergraduate Final Year (Class 16) in a structured Markdown + YAML file (`person_genome.md`) and answers questions strictly from verified records without hallucination.

---

## ✨ Key Features

- **Structured Markdown + YAML Knowledge Base (`person_genome.md`):** Human-readable and Git-friendly storage format with atomic class records, metadata tags, natural-language summaries, and optional Q&A pairs.
- **Zero-Hallucination Guardrails:**
  - **Cosine Similarity Thresholding:** Refuses to answer if no record meets the minimum semantic match score (`min_similarity`).
  - **Metadata Class Locking:** Automatically filters retrieval to a specific class when mentioned in a query (e.g., *"Class 12"*).
  - **Deterministic Greedy Decoding (`do_sample=False`):** Eliminates speculative or creative guessing.
- **Block-Level MD5 Response Caching (`qa_cache.json`):** Each class block is fingerprinted with its own MD5 hash. Editing one class invalidates only cached answers that depended on that specific class, serving all other repeated queries in `< 1 ms`.
- **CPU-Optimized Lazy LLM Loading:** Boots instantly by loading only lightweight embeddings (`BAAI/bge-small-en-v1.5`) at startup, lazy-loading `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`) into system RAM only when an uncached question is asked.
- **Interactive Split-Screen Web UI:** Add new class records, click existing class badges to load and edit records in place, trigger instant FAISS re-indexing, and chat with source attribution in the browser.

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic, PyYAML
- **Vector Search & Embeddings:** `faiss-cpu` (`IndexFlatIP`), `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **LLM Inference:** Hugging Face `transformers`, PyTorch (`Qwen/Qwen2.5-1.5B-Instruct`)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (`fetch` API)

---

## 📂 Project Structure

```text
genome-chat-bot/
├── app.py                 # FastAPI server, Markdown/YAML parser, FAISS engine & MD5 cache
├── templates/
│   └── index.html         # Split-screen studio UI (Record Editor + Genome Chat)
├── person_genome.md       # Auto-generated / user-edited structured Markdown knowledge base
├── qa_cache.json          # Persistent block-level MD5-verified Q&A cache
└── requirements.txt       # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com<your-username>/genome-chat-bot.git
cd genome-chat-bot
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```
Open your browser and navigate to **`http://127.0.0.1:8000`**.

---

## 📝 Data Format (`person_genome.md`)

Each academic year is stored as an isolated YAML + Markdown block:

```markdown
---
label: Higher Secondary Certificate (HSC) - Class 12
stage: Higher Secondary
class: 12
year: 2019
institution: Dhaka City College
group: Science
gpa: '5.00'
tags:
- higher-secondary
- class-12
---
# Higher Secondary Certificate (HSC) - Class 12

**Summary:** Passed HSC (Class 12) from Dhaka City College in 2019 in the Science group with a GPA of 5.00.

### Q&A
- **Q:** Which college did you attend for Class 12 or HSC?
  **A:** I attended Dhaka City College in the Science group and graduated in 2019.
```

---

## 📄 License

MIT License
