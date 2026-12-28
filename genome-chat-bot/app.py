import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import hashlib
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import torch
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

GENOME_FILE = Path("person_genome.md")
CACHE_FILE = Path("qa_cache.json")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"

state = {
    "records": [],
    "embed_model": None,
    "index": None,
    "tokenizer": None,
    "llm_model": None,
}


def normalize_class_sort_key(val) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        if "kg" in val.lower():
            return 0
        digits = re.search(r"\d+", val)
        if digits:
            return int(digits.group())
    return 999


def compute_block_hash(text: str) -> str:
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()[:12]


def get_md_hash() -> str:
    if not GENOME_FILE.exists():
        return ""
    return hashlib.md5(GENOME_FILE.read_bytes()).hexdigest()


def load_genome_markdown(filepath: Path = GENOME_FILE) -> list[dict]:
    if not filepath.exists():
        filepath.write_text("", encoding="utf-8")
        return []

    content = filepath.read_text(encoding="utf-8").strip()
    if not content:
        return []

    pattern = r"(?m)^---\s*\n(.*?)\n---\s*\n(.*?)(?=\n---\s*\n|\Z)"
    matches = re.findall(pattern, content, re.DOTALL)

    records = []
    for yaml_block, md_body in matches:
        metadata = yaml.safe_load(yaml_block) or {}
        if isinstance(metadata.get("tags"), list):
            metadata["tags"] = ", ".join(str(t) for t in metadata["tags"])

        raw_block = f"---\n{yaml_block.strip()}\n---\n{md_body.strip()}"
        norm_class = normalize_class_sort_key(metadata.get("class"))
        block_id = str(norm_class if norm_class != 999 else metadata.get("label", len(records)))

        records.append({
            "block_id": block_id,
            "block_hash": compute_block_hash(raw_block),
            "norm_class": norm_class,
            "content": md_body.strip(),
            "metadata": metadata,
            "raw_block": raw_block,
        })
    return records


def get_current_block_hashes() -> dict[str, str]:
    return {r["block_id"]: r["block_hash"] for r in state["records"]}


def is_cache_entry_valid(entry: dict, current_hashes: dict[str, str], global_hash: str) -> bool:
    used_blocks = entry.get("used_blocks", {})
    if not used_blocks:
        return entry.get("global_hash") == global_hash

    for block_id, saved_hash in used_blocks.items():
        if current_hashes.get(block_id) != saved_hash:
            return False
    return True


def rebuild_vector_index():
    records = load_genome_markdown(GENOME_FILE)
    state["records"] = records

    if not records:
        state["index"] = None
        return

    texts = [r["content"] for r in records]
    embeddings = state["embed_model"].encode(texts, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    state["index"] = index
    print(f"[RAG] Indexed {len(records)} records from {GENOME_FILE}.")


def get_llm():
    if state["llm_model"] is None:
        print(f"[LLM] Lazy-loading {MODEL_ID} into RAM (one-time startup)...")
        state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        model.eval()
        state["llm_model"] = model
        print("[LLM] Model ready.")
    return state["tokenizer"], state["llm_model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Startup] Loading lightweight embedding model...")
    state["embed_model"] = SentenceTransformer(EMBED_MODEL_ID)
    rebuild_vector_index()
    yield


app = FastAPI(title="Personal Genome RAG Studio", lifespan=lifespan)


class QAPair(BaseModel):
    question: str
    answer: str


class GenomeEntryRequest(BaseModel):
    class_num: int = Field(..., ge=0, le=20)
    label: str
    stage: str
    year: Optional[str] = ""
    institution: str
    location: Optional[str] = ""
    group_or_degree: Optional[str] = ""
    result_gpa: Optional[str] = ""
    tags: Optional[str] = ""
    summary: str
    qa_pairs: list[QAPair] = []


class ChatRequest(BaseModel):
    question: str


def generate_grounded_answer(
    question: str, min_similarity: float = 0.45, top_k: int = 2
) -> tuple[str, list[str], dict[str, str]]:
    if not state["records"] or state["index"] is None:
        return "Your person_genome.md file is currently empty. Add a class memory on the left first!", [], {}

    class_match = re.search(r"\bclass\s*(\d{1,2})\b", question.lower())
    target_class = int(class_match.group(1)) if class_match else None

    query_vec = state["embed_model"].encode([question], normalize_embeddings=True).astype("float32")
    scores, indices = state["index"].search(query_vec, len(state["records"]))

    matched_records = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or score < min_similarity:
            continue
        rec = state["records"][idx]
        if target_class is not None and rec["norm_class"] != target_class:
            continue
        matched_records.append((float(score), rec))
        if len(matched_records) >= top_k:
            break

    if not matched_records:
        return "I do not have information about that in my personal genome records.", [], {}

    context_blocks = []
    sources = []
    used_blocks = {}
    for score, rec in matched_records:
        meta_header = " | ".join(f"{k}: {v}" for k, v in rec["metadata"].items())
        context_blocks.append(f"[{meta_header}]\n{rec['content']}")
        sources.append(f"{rec['metadata'].get('label', 'Record')} (match: {score:.2f})")
        used_blocks[rec["block_id"]] = rec["block_hash"]

    verified_context = "\n\n---\n\n".join(context_blocks)
    tokenizer, model = get_llm()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a factual biographical assistant. Answer the user's question strictly "
                "from the provided Markdown Context. Never guess, infer, or invent details. "
                "If the answer is not explicitly stated in the Context, output ONLY: "
                "'I do not have that information in my personal genome records.'"
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{verified_context}\n\nQuestion: {question}",
        },
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return answer, sources, used_blocks


@app.get("/")
async def serve_ui():
    return FileResponse("templates/index.html")


@app.get("/api/records")
async def list_records():
    parsed_records = []
    for r in state["records"]:
        meta = r["metadata"]
        body = r["content"]

        summary_match = re.search(r"\*\*Summary:\*\*\s*(.*?)(?=\n### Q&A|\Z)", body, re.DOTALL)
        summary_text = summary_match.group(1).strip() if summary_match else ""

        qa_matches = re.findall(
            r"- \*\*Q:\*\*\s*(.*?)\n\s*\*\*A:\*\*\s*(.*?)(?=\n- \*\*Q:\*\*|\Z)",
            body,
            re.DOTALL,
        )
        qa_pairs = [{"question": q.strip(), "answer": a.strip()} for q, a in qa_matches]

        class_num = r["norm_class"] if r["norm_class"] != 999 else 1

        parsed_records.append({
            "class_num": class_num,
            "stage": meta.get("stage", ""),
            "label": meta.get("label", ""),
            "year": str(meta.get("year", "")),
            "institution": meta.get("institution", ""),
            "location": meta.get("location", ""),
            "group_or_degree": meta.get("degree") or meta.get("group") or "",
            "result_gpa": str(meta.get("cgpa") or meta.get("gpa") or ""),
            "tags": meta.get("tags", ""),
            "summary": summary_text,
            "qa_pairs": qa_pairs,
        })

    return {"count": len(parsed_records), "records": parsed_records}


@app.post("/api/records")
async def save_record(entry: GenomeEntryRequest):
    if not entry.summary.strip() or not entry.institution.strip():
        raise HTTPException(status_code=400, detail="Institution and Summary are required.")

    meta = {
        "label": entry.label.strip(),
        "stage": entry.stage.strip(),
        "class": entry.class_num,
    }
    if entry.year and entry.year.strip():
        meta["year"] = int(entry.year.strip()) if entry.year.strip().isdigit() else entry.year.strip()
    meta["institution"] = entry.institution.strip()
    if entry.location and entry.location.strip():
        meta["location"] = entry.location.strip()
    if entry.group_or_degree and entry.group_or_degree.strip():
        key_name = "degree" if entry.class_num >= 13 else "group"
        meta[key_name] = entry.group_or_degree.strip()
    if entry.result_gpa and entry.result_gpa.strip():
        key_name = "cgpa" if entry.class_num >= 13 else "gpa"
        meta[key_name] = entry.result_gpa.strip()

    tag_list = [t.strip() for t in (entry.tags or "").split(",") if t.strip()]
    if not tag_list:
        tag_list = [entry.stage.lower().replace(" ", "-"), f"class-{entry.class_num}"]
    meta["tags"] = tag_list

    yaml_str = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()

    md_lines = [
        "---",
        yaml_str,
        "---",
        f"# {entry.label.strip()}",
        "",
        f"**Summary:** {entry.summary.strip()}",
    ]

    valid_qas = [qa for qa in entry.qa_pairs if qa.question.strip() and qa.answer.strip()]
    if valid_qas:
        md_lines.extend(["", "### Q&A"])
        for qa in valid_qas:
            md_lines.append(f"- **Q:** {qa.question.strip()}")
            md_lines.append(f"  **A:** {qa.answer.strip()}")

    new_block = "\n".join(md_lines)

    existing = [
        r for r in state["records"]
        if normalize_class_sort_key(r["metadata"].get("class")) != entry.class_num
    ]
    all_blocks = [
        (normalize_class_sort_key(r["metadata"].get("class")), r["raw_block"])
        for r in existing
    ]
    all_blocks.append((entry.class_num, new_block))
    all_blocks.sort(key=lambda x: x[0])

    GENOME_FILE.write_text("\n\n".join(b[1] for b in all_blocks) + "\n", encoding="utf-8")

    rebuild_vector_index()
    return {"status": "saved", "total_records": len(state["records"])}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    cache_data = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    current_hashes = get_current_block_hashes()
    global_hash = get_md_hash()

    key = question.lower()
    if key in cache_data and is_cache_entry_valid(cache_data[key], current_hashes, global_hash):
        cached_item = cache_data[key]
        return {
            "answer": cached_item["answer"],
            "sources": cached_item.get("sources", []),
            "cached": True,
        }

    answer, sources, used_blocks = generate_grounded_answer(question)
    cache_data[key] = {
        "answer": answer,
        "sources": sources,
        "used_blocks": used_blocks,
        "global_hash": global_hash,
    }
    CACHE_FILE.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"answer": answer, "sources": sources, "cached": False}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
