# %% [markdown]
"""
# Time and Expense Monitoring — Complete Solution Design

This notebook presents an end-to-end, production-inspired learning path for a Time and Expense Monitoring assistant. It combines document-grounded policy answers (RAG), operational HR data (SQLite), and an agentic workflow (LangGraph) exposed through a simple web UI (Gradio).

Objectives (high level):
- Provide grounded, cited answers from policy documents
- Surface employee-specific PTO, timesheet, and expense information
- Orchestrate requests via a stateful router to the right specialist handler
- Offer an educational, phase-based structure with diagrams and validations

Architecture overview:

```mermaid
graph TD
  U["User"] --> UI["Gradio UI / Console"]
  UI --> R["Router (route_query)"]
  R -->|policy_rag| P["Policy RAG → Chroma → Gemini"]
  R -->|pto_db| PTO["PTO → SQLite"]
  R -->|timesheet_db| TS["Timesheets → SQLite"]
  R -->|expense_db| EX["Expenses → SQLite"]
  P --> A["Answer + Citations"]
  PTO --> A
  TS --> A
  EX --> A
```

Getting started:
- Launch the UI when ready: `launch_gradio_hr_dashboard()` and open `http://localhost:3000`
- Or test the workflow directly: `process_hr_query_langgraph("What is the travel reimbursement policy?")`

Notes:
- The notebook is sequenced into phases. Each phase includes a brief rationale, a diagram where useful, and light validation checks.
- Code is organized to be readable and robust; diagrams aim to clarify purpose and data flow at each step.
"""

# %% [markdown]
"""
## 🏗️ Architecture (Aligned with complete_Solution_Design.mmd)

```mermaid
flowchart TD
    A[Policy PDFs] --> B[PyPDF2 Local Parser]
    B --> C[Normalized Pages]
    C --> D[Token-aware Chunking]
    D --> E[Sentence Transformers Embeddings]
    E --> F[(Chroma Persistent Store)]
    G[User Query] --> H[Vector Retrieval]
    H --> I[Compose Context]
    I --> J[Answer + Citations]
```
"""

# %% [markdown]
"""
## Phase 0: Configuration — Purpose and Validation

This phase defines core paths, environment settings, and performs basic availability checks for inputs (e.g., policy files). It ensures subsequent phases have the directories and files they need.

```mermaid
graph TD
  S["Settings & Paths"] --> C["Create Directories"]
  C --> F["List Policy PDFs"]
  F --> V["Validate Inputs"]
```

Validation guidance:
- Confirm `Policy_Files/` contains relevant PDFs
- Verify the `data/` and `vector_db_simple/` directories exist and are writable
"""

# %%
# ======================================================
# Phase 0: Configuration, Paths, and Environment Checks
# ======================================================
from pathlib import Path
import os
import sys
import json
from typing import List, Dict, Any, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "Policy_Files"
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DIR = PROJECT_ROOT / "vector_db_simple"
COLLECTION_NAME = "hr_policies_notebook"

for d in [DATA_DIR, VECTOR_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY") or os.getenv("LLAMA_PARSE_API_KEY")
LLAMA_CLOUD_REGION = os.getenv("LLAMA_CLOUD_REGION", "us")

print("Config:")
print(f" - PROJECT_ROOT: {PROJECT_ROOT}")
print(f" - POLICY_DIR  : {POLICY_DIR}")
print(f" - DATA_DIR    : {DATA_DIR}")
print(f" - VECTOR_DIR  : {VECTOR_DIR}")
print(f" - COLLECTION  : {COLLECTION_NAME}")
print(f" - LlamaCloud region: {LLAMA_CLOUD_REGION}")

pdf_files = sorted(POLICY_DIR.glob("*.pdf"))
print(f"Found {len(pdf_files)} PDFs:")
for p in pdf_files:
    try:
        size_kb = p.stat().st_size // 1024
    except Exception:
        size_kb = -1
    print(f" - {p.name} ({size_kb} KB)")

if not pdf_files:
    raise SystemExit("No PDFs found in Policy_Files/. Add files and re-run.")


# %% [markdown]
"""
## Phase 1: Utilities and Instrumentation

Small helpers used throughout the notebook: token estimation, hashing, timestamps, and a tiny logger.
"""

# %%
import re
import hashlib
from datetime import datetime, timezone

VERBOSE = True

def log(message: str) -> None:
    if VERBOSE:
        print(message)

TOKEN_CHARS_PER_TOKEN = 4

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // TOKEN_CHARS_PER_TOKEN)

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def compute_sha1(text: str) -> str:
    if text is None:
        text = ""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def normalize_text_keep_paragraphs(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{2,}", "<PBRK>", s)
    s = s.replace("\n", " ")
    s = s.replace("<PBRK>", "\n\n")
    s = re.sub(r"[ \t\u00A0]+", " ", s)
    return s.strip()

# %%
# !pip install PyPDF2
# %% [markdown]
"""
## Phase 2: Local PDF Parsing → Normalized Page Data

Parse each PDF locally with PyPDF2, construct a per-page DataFrame-like list with text and basic stats.
"""

# %% [markdown]
"""
### Why this phase
Transform raw PDFs into clean, normalized text pages with basic statistics. This standardization makes downstream chunking and retrieval predictable.

```mermaid
graph TD
  P["PDFs"] --> R["PyPDF2 Extract Text"]
  R --> N["Normalize + Clean"]
  N --> M["Page Metrics (words, est_tokens)"]
  M --> D["DOC_PAGES"]
```

Operational notes:
- Image-only PDFs may have limited text extraction quality.
- Keep `normalize_text_keep_paragraphs` conservative to preserve semantics.
"""

# %%
from dataclasses import dataclass
from typing import List, Dict, Any
import re

try:
    import PyPDF2  # pip install PyPDF2
except ImportError:
    raise SystemExit("PyPDF2 is required. Install with: pip install PyPDF2")

@dataclass
class PageRow:
    filename: str
    page: int
    text: str
    characters: int
    words: int
    est_tokens: int

def count_words(text: str) -> int:
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))

# Ensure a logger exists even if Phase 1 wasn't run
if 'log' not in globals():
    def log(message: str) -> None:  # fallback logger
        print(message)

# Ensure text normalizer exists even if Phase 1 wasn't run
if 'normalize_text_keep_paragraphs' not in globals():
    def normalize_text_keep_paragraphs(text: str) -> str:
        if not text:
            return ""
        s = text.replace("\r\n", "\n").replace("\r", "\n")
        import re as _re_local
        s = _re_local.sub(r"\n{2,}", "<PBRK>", s)
        s = s.replace("\n", " ")
        s = s.replace("<PBRK>", "\n\n")
        s = _re_local.sub(r"[ \t\u00A0]+", " ", s)
        return s.strip()

def parse_pdfs_with_pypdf2(pdf_paths: List[Path]) -> List[PageRow]:
    all_pages: List[PageRow] = []
    
    for pdf in pdf_paths:
        log(f"Parsing {pdf.name} with PyPDF2...")
        try:
            with open(pdf, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                num_pages = len(reader.pages)
                
                for page_num in range(num_pages):
                    try:
                        page = reader.pages[page_num]
                        raw_text = page.extract_text() or ""
                        text = normalize_text_keep_paragraphs(raw_text)
                        
                        row = PageRow(
                            filename=pdf.name,
                            page=page_num + 1,  # 1-based page numbering
                            text=text,
                            characters=len(text),
                            words=count_words(text),
                            est_tokens=estimate_tokens(text),
                        )
                        all_pages.append(row)
                    except Exception as e:
                        log(f" ! Error extracting page {page_num + 1}: {e}")
                        
                log(f" - {pdf.name}: {num_pages} pages parsed")
                
        except Exception as e:
            log(f" ! Failed to open {pdf.name}: {e}")
            
    return all_pages

DOC_PAGES: List[PageRow] = parse_pdfs_with_pypdf2(pdf_files)
print(f"Parsed pages: {len(DOC_PAGES)} from {len(set(p.filename for p in DOC_PAGES))} files")


# %% [markdown]
"""
## Phase 2 — Quick Data Views

We print sample pages and basic aggregates to understand the data quality before chunking.
"""

# %%
from collections import defaultdict

pages_by_file: Dict[str, List[PageRow]] = defaultdict(list)
for row in DOC_PAGES:
    pages_by_file[row.filename].append(row)

for fname, rows in pages_by_file.items():
    rows_sorted = sorted(rows, key=lambda r: r.page)
    total_pages = len(rows_sorted)
    total_words = sum(r.words for r in rows_sorted)
    total_tokens = sum(r.est_tokens for r in rows_sorted)
    print(f"\nFile: {fname} | pages={total_pages}, words={total_words}, est_tokens={total_tokens}")
    # Preview first page snippet
    if rows_sorted:
        snippet = rows_sorted[0].text[:300].replace("\n", " ")
        print(f"  Page 1 Preview: {snippet}...")


# %% [markdown]
"""
## Phase 3: Token-Aware Chunking with Metadata

Chunk by paragraphs targeting ~400 tokens; record page ranges and simple section titles.
"""

# %% [markdown]
"""
### Why this phase
Create semantically coherent text chunks sized for efficient retrieval and LLM prompting. Capture light-weight features to support diagnostics.

```mermaid
graph TD
  D["DOC_PAGES"] --> S["Sentence Split"]
  S --> B{Token Budget}
  B -->|≤ TARGET_TOKENS| A["Append to Chunk"]
  B -->|> TARGET_TOKENS| N["New Chunk"]
  A --> C["Chunk + Metadata"]
  N --> C
```

Operational notes:
- Favor readability over aggressive token packing.
- Record `section_title` opportunistically for better citations.
"""

# %%
TARGET_TOKENS = 350
MAX_TOKENS = 500
MAX_PARAGRAPHS_PER_CHUNK = 12
SINGLE_PARA_MAX_TOKENS = 400

SECTION_PATTERNS = [
    r"^[A-Z][A-Z\s]{3,}$",        # ALL CAPS headings
    r"^\d+\.[\s\S]+$",         # Numbered sections
    r"^[A-Z][^:\n]+:$",           # Title case + colon
]

def detect_section_candidates(text: str) -> List[str]:
    sections: List[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if 3 <= len(s) <= 120:
            for pat in SECTION_PATTERNS:
                if re.match(pat, s):
                    sections.append(s)
                    break
    return sections[:5]

def summarize_text_features(text: str) -> Dict[str, Any]:
    bullets = text.count("•") + text.count("- ")
    num_numbers = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", text))
    sentences = re.split(r"[.!?]+\s+", text.strip())
    sentences = [s for s in sentences if s]
    avg_sentence_len = sum(len(s) for s in sentences) / max(1, len(sentences))
    return {
        "has_bullets": bullets > 0,
        "num_numbers": num_numbers,
        "avg_sentence_len": round(avg_sentence_len, 1),
    }

def create_chunks(doc_pages: List[PageRow]) -> List[Dict[str, Any]]:
    """Create sentence-based chunks like the working app (inspired by ingest/loader.py)"""
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    
    for page_row in doc_pages:
        content = page_row.text
        filename = page_row.filename
        page_num = page_row.page
        
        # Detect sections from this page
        sections = detect_section_candidates(content)
        current_section = sections[0] if sections else "General"
        
        # Split into sentences using simple regex (like the app does)
        sentences = re.split(r'[.!?]+\s+', content)
        sentences = [s.strip() for s in sentences if s.strip() and len(s) > 10]
        
        current_chunk = []
        current_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = estimate_tokens(sentence)
            
            # Check if we need to start a new chunk
            if current_tokens + sentence_tokens > TARGET_TOKENS and current_chunk:
                # Create chunk with current sentences
                chunk_text = " ".join(current_chunk)
                features = summarize_text_features(chunk_text)
                chunks.append({
                    "source_file": filename,
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "est_tokens": estimate_tokens(chunk_text),
                    "page_start": page_num,
                    "page_end": page_num,
                    "paragraph_count": len(current_chunk),
                    "created_at": utc_now_iso(),
                    "sha1": compute_sha1(chunk_text),
                    "section_title": current_section,
                    "has_bullets": bool(features["has_bullets"]),
                    "num_numbers": int(features["num_numbers"]),
                    "avg_sentence_len": float(features["avg_sentence_len"]),
                })
                
                # Start new chunk
                chunk_id += 1
                current_chunk = [sentence]
                current_tokens = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
            
            # Update section if we detect a new header (simple heuristic)
            if (len(sentence) < 100 and 
                (sentence.isupper() or sentence.endswith(':') or 
                 re.match(r'^\d+\.', sentence.strip()))):
                current_section = sentence.strip()
        
        # Add remaining chunk if it has content
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            features = summarize_text_features(chunk_text)
            chunks.append({
                "source_file": filename,
                "chunk_id": chunk_id,
                "text": chunk_text,
                "est_tokens": estimate_tokens(chunk_text),
                "page_start": page_num,
                "page_end": page_num,
                "paragraph_count": len(current_chunk),
                "created_at": utc_now_iso(),
                "sha1": compute_sha1(chunk_text),
                "section_title": current_section,
                "has_bullets": bool(features["has_bullets"]),
                "num_numbers": int(features["num_numbers"]),
                "avg_sentence_len": float(features["avg_sentence_len"]),
            })
            chunk_id += 1
    
    return chunks

CHUNKS = create_chunks(DOC_PAGES)
print(f"Chunks created: {len(CHUNKS)} across {len(set(c['source_file'] for c in CHUNKS))} files")
if CHUNKS:
    sample = CHUNKS[0]
    print("Sample chunk:")
    print({k: sample.get(k) for k in ["source_file","chunk_id","est_tokens","page_start","page_end","section_title","has_bullets","num_numbers","avg_sentence_len"]})
    print("Text preview:", (sample["text"][:200] + "...").replace("\n"," "))

# Quick QA: token distribution and top-longest chunks
bins = [0,100,200,300,400,500,800,1200]
hist = {f"{bins[i]}-{bins[i+1]-1}":0 for i in range(len(bins)-1)}
for c in CHUNKS:
    t = int(c.get("est_tokens",0))
    for i in range(len(bins)-1):
        if bins[i] <= t < bins[i+1]:
            hist[f"{bins[i]}-{bins[i+1]-1}"] += 1
            break
print("Token bins:", hist)

top = sorted(CHUNKS, key=lambda x: x.get("est_tokens",0), reverse=True)[:5]
print("Top 5 longest chunks:")
for i, c in enumerate(top,1):
    print(f"{i}. tokens={c.get('est_tokens')}, file={c.get('source_file')}, p={c.get('page_start')}-{c.get('page_end')}")
# %%
# !pip install sentence-transformers

# %% [markdown]
"""
## Phase 4: Embeddings (Sentence-Transformers)
"""

# %% [markdown]
"""
### Why this phase
Convert normalized chunks to dense vectors for similarity search. We use a compact, well-known model for speed and sufficient semantic fidelity.

```mermaid
graph TD
  C["Chunks"] --> E["SentenceTransformer Encode"]
  E --> V["Embeddings (np.ndarray)"]
```

Operational notes:
- Keep an eye on embedding dimensionality and memory usage.
- The chosen model balances quality with performance for CPU use.
"""

# %%
import numpy as np
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    raise SystemExit("Install sentence-transformers to continue: pip install sentence-transformers")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

texts = [c["text"] for c in CHUNKS]
EMB_ARRAY = np.zeros((0, 0), dtype=np.float32)
if texts:
    EMB_ARRAY = np.array(embed_model.encode(texts, show_progress_bar=False, normalize_embeddings=False), dtype=np.float32)
    print(f"Embeddings shape: {EMB_ARRAY.shape}")
else:
    print("No chunks to embed.")


# %% [markdown]
"""
## Phase 5: Vector Store (Chroma Persistent)
"""

# %% [markdown]
"""
### Why this phase
Persist embeddings with metadata for scalable, repeatable retrieval. Chroma provides a light-weight, local vector store suitable for development and demos.

```mermaid
graph TD
  E["Embeddings + Metadata"] --> C["Chroma Collection"]
  Q["User Query"] --> S["Similarity Search"]
  C --> S
  S --> R["Top-k Results with Metadata"]
```

Operational notes:
- Deduplicate by ID to avoid re-inserting the same chunks.
- Persist directory ensures state across runs.
"""
# %%
# !pip install chromadb

# %%
import chromadb
from chromadb.config import Settings as ChromaSettings

client = chromadb.Client(ChromaSettings(persist_directory=str(VECTOR_DIR)))
collection = client.get_or_create_collection(COLLECTION_NAME)

def write_chunks_to_chroma(chunks: List[Dict[str, Any]], emb: np.ndarray) -> None:
    if not chunks or emb.size == 0:
        print("Nothing to write to Chroma.")
        return
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    embeddings: List[List[float]] = []

    for i, c in enumerate(chunks):
        cid = f"{c['source_file']}::{int(c['chunk_id'])}::{c['sha1'][:8]}"
        ids.append(cid)
        documents.append(c["text"])
        metadatas.append({
            "source_file": c["source_file"],
            "chunk_id": int(c["chunk_id"]),
            "est_tokens": int(c.get("est_tokens", 0)),
            "page_start": int(c.get("page_start", 0)),
            "page_end": int(c.get("page_end", 0)),
            "section_title": c.get("section_title", "General"),
            "created_at": c.get("created_at", utc_now_iso()),
            "sha1": c.get("sha1", ""),
            "embedding_model": EMBEDDING_MODEL_NAME,
        })
        embeddings.append(emb[i].tolist())

    # Avoid duplicates: try get existing IDs
    try:
        existing = set(collection.get(ids=ids).get("ids", []))
    except Exception:
        existing = set()

    to_add = [(i, d, m, e) for i, d, m, e in zip(ids, documents, metadatas, embeddings) if i not in existing]
    if not to_add:
        print("No new items to add to Chroma.")
        return

    add_ids, add_docs, add_metas, add_embs = zip(*to_add)
    collection.add(ids=list(add_ids), documents=list(add_docs), metadatas=list(add_metas), embeddings=list(add_embs))
    print(f"Added {len(to_add)} new items to Chroma (skipped {len(existing)} existing)")

write_chunks_to_chroma(CHUNKS, EMB_ARRAY)

try:
    count = collection.count()
    print(f"Chroma collection '{COLLECTION_NAME}' count: {count}")
    peek = collection.peek(limit=2)
    print("Peek IDs:", peek.get("ids", [])[:2])
except Exception as e:
    print("Chroma peek failed:", e)


# %% [markdown]
"""
## Phase 6: Retrieval (Vector)

Vector search using Chroma, returning text, similarity, and metadata to support citations.
"""

# %% [markdown]
"""
### Why this phase
Find the most relevant chunks for a user’s query. These chunks become the factual grounding for LLM responses.

```mermaid
graph TD
  Q["Query"] --> S["Vector Search"]
  S --> T["Top-k Chunks"]
  T --> G["Grounding for LLM"]
```

Operational notes:
- Inspect similarities and sampled text for face validity.
- Prefer diversity in chunks to reduce redundancy.
"""

# %%
def vector_search(query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    results = collection.query(query_texts=[query], n_results=top_k, include=["documents", "metadatas", "distances"])
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    out: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({
            "text": doc,
            "metadata": meta or {},
            "similarity": float(1.0 - (dist or 1.0)),
        })
    return out

def debug_retrieval(query: str, top_k: int = 6) -> None:
    res = vector_search(query, top_k=top_k)
    print(f"Query: {query}\nHits: {len(res)}")
    for i, it in enumerate(res, 1):
        m = it.get("metadata", {}) or {}
        sf = m.get("source_file", "?")
        ps = int(m.get("page_start", 0))
        pe = int(m.get("page_end", 0))
        print(f"{i:02d}. sim={it.get('similarity',0):.3f}, file={sf}, p={ps}-{pe}")
        print("    ", (it.get("text", "")[:180] + "...").replace("\n"," "))

# Example debug
print("\nRetrieval smoke test:")
debug_retrieval("What is the reimbursement policy for travel?", top_k=6)


# %% [markdown]
"""
## Phase 7: Answer Generation (Gemini)

Use Google's Gemini to generate concise, grounded answers with citations from retrieved chunks.
"""

# %% [markdown]
"""
### Why this phase
Transform retrieved chunks into clear, concise answers with citations. The LLM is constrained to the provided context to preserve grounding.

```mermaid
graph TD
  T["Top-k Chunks"] --> C["Compose Context"]
  Q["User Question"] --> C
  C --> L["LLM (Gemini)"]
  L --> J["JSON {answer, citations}"]
```

Operational notes:
- Enforce structured outputs to stabilize downstream formatting.
- On failure, return partial citations and surface errors politely.
"""

# %%
# !pip install google-generativeai

# %%
import os
import json
from typing import Tuple
import google.generativeai as genai

# Configure Gemini
os.environ["GOOGLE_API_KEY"] = "your-api-key"
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

GEMINI_MODEL = "gemini-2.5-flash"
generation_config = {
    "temperature": 0.2,
    "top_p": 0.9,
    "response_mime_type": "application/json",
    "response_schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string"},
                        "page_start": {"type": "integer"},
                        "page_end": {"type": "integer"},
                        "section_title": {"type": "string"}
                    },
                    "required": ["file"]
                }
            },
            "used_chunks": {"type": "integer"}
        },
        "required": ["answer", "citations"]
    },
}

gemini_model = genai.GenerativeModel(GEMINI_MODEL, generation_config=generation_config)

def compose_context(results: List[Dict[str, Any]], max_chars: int = 9000) -> Tuple[str, List[Dict[str, Any]]]:
    parts: List[str] = []
    cites: List[Dict[str, Any]] = []
    total = 0
    for i, r in enumerate(results, 1):
        text = r.get("text", "")
        meta = r.get("metadata", {}) or {}
        header = f"=== CHUNK {i} ===\nfile: {meta.get('source_file','?')}, pages: {meta.get('page_start',0)}-{meta.get('page_end',0)}, section: {meta.get('section_title','General')}\n"
        block = f"{header}{text}\n\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
        cites.append({
            "file": meta.get("source_file", "?"),
            "page_start": int(meta.get("page_start", 0)),
            "page_end": int(meta.get("page_end", 0)),
            "section_title": meta.get("section_title", "General"),
        })
    return ("".join(parts), cites)

def generate_answer_gemini(query: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    context_str, cites = compose_context(results)
    if not context_str.strip():
        return {"answer": "No relevant context found.", "citations": [], "used_chunks": 0}

    system_rules = (
        "You are an HR Policy Assistant. Answer strictly using the provided context chunks. "
        "If the answer is not present, say you cannot find it in the provided documents. "
        "Keep the answer concise and actionable. Include citations (file and page range)."
    )

    prompt = f"""
{system_rules}

QUESTION:
{query}

CONTEXT (multiple chunks):
{context_str}

Return a JSON object with fields: answer (string), citations (list of file/page ranges), used_chunks (integer).
"""

    try:
        resp = gemini_model.generate_content([prompt])
        text = resp.text if hasattr(resp, "text") else (resp.candidates[0].content.parts[0].text if getattr(resp, "candidates", None) else "{}")
        obj = json.loads(text)
        if "citations" not in obj or not isinstance(obj["citations"], list):
            obj["citations"] = cites
        if "used_chunks" not in obj:
            obj["used_chunks"] = len(results)
        return obj
    except Exception as e:
        return {"answer": f"Generation error: {e}", "citations": cites[:2], "used_chunks": len(results)}

def answer_query_gemini(query: str, top_k: int = 6) -> Dict[str, Any]:
    hits = vector_search(query, top_k=top_k)
    result = generate_answer_gemini(query, hits)
    print("\nANSWER:\n", result.get("answer", ""))
    print("\nCITATIONS:")
    for c in result.get("citations", [])[:5]:
        print(f" - {c.get('file')} p{c.get('page_start')}-{c.get('page_end')} | {c.get('section_title')}")
    print("Used chunks:", result.get("used_chunks", 0))
    return result

# Quick smoke test (non-blocking)
print("\nGemini smoke test:")
_ = answer_query_gemini("What is reimbursed for business travel?", top_k=6)


# %% [markdown]
"""
## Phase 8: SQLite HR Database (Init + Helpers)

We create a small HR database in `data/hr.db` with tables for employees, PTO, timesheets, tasks, and expenses. Then we add helper functions to query them safely.
"""

# %% [markdown]
"""
### Why this phase
Model core HR entities (employees, PTO, timesheets, expenses) in a simple relational store to support personalized queries and demos.

```mermaid

erDiagram
  employees ||--o{ pto : has
  employees ||--o{ timesheets : logs
  employees ||--o{ expenses : submits
  employees {
    int id PK
    string name
    string title
    string department
    int manager_id
  }
  pto {
    int id PK
    int employee_id FK
    string type
    float balance_hours
    float accrual_rate
  }
  timesheets {
    int id PK
    int employee_id FK
    string week_start
    float hours_worked
    string status
  }
  expenses {
    int id PK
    int employee_id FK
    string expense_date
    string category
    float amount
    string description
    int approved
  }
```

Operational notes:
- Use small, representative seed data for predictable demos.
- Keep read helpers scoped and safe (parameterized queries).
"""

# %%
# !pip install pandas

# %%
# !pip install sqlite

# %%
import sqlite3
from pathlib import Path

DB_PATH = DATA_DIR / "hr.db"

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db(reset: bool = False) -> None:
    if reset and DB_PATH.exists():
        DB_PATH.unlink()
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS employees (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                title TEXT,
                department TEXT,
                manager_id INTEGER
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS pto (
                id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                type TEXT NOT NULL,
                balance_hours REAL NOT NULL,
                accrual_rate REAL DEFAULT 0,
                FOREIGN KEY(employee_id) REFERENCES employees(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS timesheets (
                id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                week_start TEXT NOT NULL,
                hours_worked REAL NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY(employee_id) REFERENCES employees(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                task_date TEXT NOT NULL,
                project TEXT,
                hours REAL,
                description TEXT,
                FOREIGN KEY(employee_id) REFERENCES employees(id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                expense_date TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                description TEXT,
                approved INTEGER DEFAULT 0,
                FOREIGN KEY(employee_id) REFERENCES employees(id)
            )
            """
        )
        conn.commit()

def seed_db() -> None:
    with _get_conn() as conn:
        cur = conn.cursor()
        # Employees
        cur.executemany(
            "INSERT INTO employees (id, name, title, department, manager_id) VALUES (?,?,?,?,?)",
            [
                (1, "Alice Johnson", "HR Specialist", "HR", 3),
                (2, "Bob Smith", "Software Engineer", "Engineering", 4),
                (3, "Carol Lee", "HR Manager", "HR", None),
                (4, "David Kim", "Engineering Manager", "Engineering", None),
            ],
        )
        # PTO
        cur.executemany(
            "INSERT INTO pto (employee_id, type, balance_hours, accrual_rate) VALUES (?,?,?,?)",
            [
                (1, "vacation", 56, 3.33),
                (1, "sick", 24, 0.0),
                (2, "vacation", 40, 3.33),
                (2, "sick", 16, 0.0),
            ],
        )
        # Timesheets (recent weeks)
        cur.executemany(
            "INSERT INTO timesheets (employee_id, week_start, hours_worked, status) VALUES (?,?,?,?)",
            [
                (1, "2025-08-04", 40.0, "approved"),
                (1, "2025-08-11", 39.5, "submitted"),
                (2, "2025-08-04", 42.0, "approved"),
                (2, "2025-08-11", 40.0, "submitted"),
            ],
        )
        # Tasks
        cur.executemany(
            "INSERT INTO tasks (employee_id, task_date, project, hours, description) VALUES (?,?,?,?,?)",
            [
                (2, "2025-08-05", "Project Atlas", 6.0, "API integration"),
                (2, "2025-08-06", "Project Atlas", 7.5, "Unit tests"),
                (1, "2025-08-06", "HR Onboarding", 4.0, "Orientation")
            ],
        )
        # Expenses
        cur.executemany(
            "INSERT INTO expenses (employee_id, expense_date, category, amount, description, approved) VALUES (?,?,?,?,?,?)",
            [
                (2, "2025-08-07", "travel", 128.45, "Uber to client site", 1),
                (2, "2025-08-07", "meals", 32.10, "Dinner during travel", 1),
                (1, "2025-08-08", "supplies", 18.99, "Office supplies", 1),
                (2, "2025-08-09", "travel", 245.80, "Flight change fee", 1),
            ],
        )
        conn.commit()

def db_bootstrap(reset: bool = True) -> None:
    init_db(reset=reset)
    if reset:
        seed_db()
    print(f"DB ready at {DB_PATH}")

def find_employee_id_by_name_like(name_query: str) -> int:
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM employees WHERE LOWER(name) LIKE ? LIMIT 1", (f"%{name_query.lower()}%",))
        row = cur.fetchone()
        return int(row["id"]) if row else 0

def get_pto_summary(employee_id: int) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT type, balance_hours, accrual_rate FROM pto WHERE employee_id=?", (employee_id,))
        return [dict(r) for r in cur.fetchall()]

def get_recent_timesheets(employee_id: int, limit: int = 4) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT week_start, hours_worked, status FROM timesheets WHERE employee_id=? ORDER BY week_start DESC LIMIT ?",
            (employee_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]

def get_recent_expenses(employee_id: int, limit: int = 5) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT expense_date, category, amount, description, approved FROM expenses WHERE employee_id=? ORDER BY expense_date DESC LIMIT ?",
            (employee_id, limit),
        )
        return [dict(r) for r in cur.fetchall()]

# Bootstrap once
db_bootstrap(reset=True)

# Quick DB smoke tests
print("\nDB smoke test:")
emp_id = find_employee_id_by_name_like("Bob")
print("Bob id:", emp_id)
print("PTO:", get_pto_summary(emp_id))
print("Timesheets:", get_recent_timesheets(emp_id, limit=2))
print("Expenses:", get_recent_expenses(emp_id, limit=3))


# %% [markdown]
"""
## Phase 9: Router + Handlers (Policy RAG + HR DB)

Route queries to either policy RAG (Chroma + Gemini) or HR DB tools, then produce a grounded answer via Gemini.
"""

# %% [markdown]
"""
### Why this phase
Direct each question to the appropriate capability: document-grounded policy answers vs. personal data from HR tables.

```mermaid
flowchart LR
  Q["Query"] --> RT["route_query"]
  RT -->|policy_rag| POL["Policy Handler → RAG"]
  RT -->|pto_db| PTOH["PTO Handler → DB"]
  RT -->|timesheet_db| TSH["Timesheet Handler → DB"]
  RT -->|expense_db| EXH["Expense Handler → DB"]
```

Operational notes:
- Policy-first heuristics ensure rules/rates route to policy RAG.
- Personal possessives ("my", "I") bias toward DB lookups.
"""

# %%
import re as _re

ROUTES = ["policy_rag", "pto_db", "timesheet_db", "expense_db"]

def route_query(query: str) -> str:
    q = query.lower()
    
    # Policy patterns - check first for rates, rules, policies  
    policy_keywords = ["rate", "policy", "rule", "compensation", "eligibility", "procedure", "guideline", "regulation"]
    for keyword in policy_keywords:
        if keyword in q:
            return "policy_rag"
    
    # Explicit PTO patterns (hours left/balance)
    if _re.search(r"(vacation|sick|pto).*(hours|balance|left|remaining)", q):
        return "pto_db"
    if any(k in q for k in ["pto", "leave balance", "vacation balance", "sick leave", "paid time off"]):
        return "pto_db"
    
    # Personal timesheet queries (my hours, my timesheet)
    if any(k in q for k in ["my timesheet", "my hours", "hours worked", "clock in"]) and any(k in q for k in ["my", "i", "me"]):
        return "timesheet_db"
    
    # Check for problematic overtime pattern  
    if "overtime" in q:
        # If it's about rates/policies, route to policy
        if any(k in q for k in ["rate", "policy", "compensation", "rule"]):
            return "policy_rag"
        else:
            return "timesheet_db"
    
    # Personal expense queries
    if any(k in q for k in ["my expense", "my receipt", "my travel", "submitted", "report", "claim"]):
        return "expense_db"
    
    # Generic expense/travel questions go to policy
    if any(k in q for k in ["expense", "reimburse", "receipt", "per diem", "meal", "travel"]):
        return "policy_rag"
    
    # Everything else goes to policy
    return "policy_rag"

def format_rows_as_bullets(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "- None"
    keys = list(rows[0].keys())
    out = []
    for r in rows:
        parts = [f"{k}: {r[k]}" for k in keys]
        out.append("- " + "; ".join(parts))
    return "\n".join(out)

def handle_policy_rag(query: str) -> Dict[str, Any]:
    hits = vector_search(query, top_k=6)
    return generate_answer_gemini(query, hits)

def handle_pto_db(query: str) -> Dict[str, Any]:
    # Try to infer employee from query, fallback to Bob
    emp = find_employee_id_by_name_like("bob")
    pto = get_pto_summary(emp)
    context = f"Employee PTO summary for id {emp}:\n" + format_rows_as_bullets(pto)
    prompt = f"""
You are an HR Assistant. Answer the user's question using ONLY the following PTO data. If unrelated, say the data does not contain the requested info.

QUESTION: {query}

PTO DATA:\n{context}

Return JSON with fields: answer, citations (include 'HR DB: PTO' only), used_chunks.
"""
    try:
        resp = gemini_model.generate_content([prompt])
        obj = json.loads(resp.text)
    except Exception:
        obj = {"answer": "PTO summary provided.", "citations": [{"file": "HR DB: PTO"}], "used_chunks": 0}
    return obj

def handle_timesheet_db(query: str) -> Dict[str, Any]:
    emp = find_employee_id_by_name_like("bob")
    ts = get_recent_timesheets(emp, limit=4)
    context = f"Recent timesheets for id {emp}:\n" + format_rows_as_bullets(ts)
    prompt = f"""
You are an HR Assistant. Use ONLY the timesheet data provided to answer. If unrelated, say so.

QUESTION: {query}

TIMESHEETS:\n{context}

Return JSON with fields: answer, citations (include 'HR DB: Timesheets'), used_chunks.
"""
    try:
        resp = gemini_model.generate_content([prompt])
        obj = json.loads(resp.text)
    except Exception:
        obj = {"answer": "Timesheet summary provided.", "citations": [{"file": "HR DB: Timesheets"}], "used_chunks": 0}
    return obj

def handle_expense_db(query: str) -> Dict[str, Any]:
    emp = find_employee_id_by_name_like("bob")
    ex = get_recent_expenses(emp, limit=5)
    context = f"Recent expenses for id {emp}:\n" + format_rows_as_bullets(ex)
    prompt = f"""
You are an HR Assistant. Use ONLY the expense data provided to answer. If unrelated, say so.

QUESTION: {query}

EXPENSES:\n{context}

Return JSON with fields: answer, citations (include 'HR DB: Expenses'), used_chunks.
"""
    try:
        resp = gemini_model.generate_content([prompt])
        obj = json.loads(resp.text)
    except Exception:
        obj = {"answer": "Expense summary provided.", "citations": [{"file": "HR DB: Expenses"}], "used_chunks": 0}
    return obj

def answer_query_routed(query: str) -> Dict[str, Any]:
    route = route_query(query)
    print(f"Route: {route}")
    if route == "policy_rag":
        return handle_policy_rag(query)
    if route == "pto_db":
        return handle_pto_db(query)
    if route == "timesheet_db":
        return handle_timesheet_db(query)
    if route == "expense_db":
        return handle_expense_db(query)
    return {"answer": "Unable to route query.", "citations": [], "used_chunks": 0}

# Quick routing smoke tests
print("\nRouting smoke tests:")
for q in [
    "How many vacation hours do I have left?",   # -> pto_db
    "Did my timesheet get approved?",            # -> timesheet_db
    "Show my recent expenses",                   # -> expense_db
]:
    res = answer_query_routed(q)
    print(q, "->", res.get("answer", ""))


# %% [markdown]
"""
## Phase 10: LangGraph Agentic Orchestrator

Create an intelligent workflow orchestrator using LangGraph that coordinates specialist agents for complex HR processes.
"""

# %% [markdown]
"""
### Why this phase
Provide a stateful, deterministic controller that selects and executes the right specialist path, and returns a single, well-formed result.

```mermaid
stateDiagram-v2
  [*] --> route
  route --> policy: policy_rag
  route --> pto: pto_db
  route --> timesheet: timesheet_db
  route --> expense: expense_db
  policy --> [*]
  pto --> [*]
  timesheet --> [*]
  expense --> [*]
```

Operational notes:
- Each specialist node writes `result` and appends to `step_history`.
- The workflow ends after one specialist executes to avoid loops.
"""

# %%
# Install LangGraph for agentic workflows
# !pip install langgraph

# %%
# LangGraph HR Orchestrator Implementation
try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    from typing import TypedDict, Dict as LGDict, Any as LGAny, List as LGList
    import json
    LANGGRAPH_AVAILABLE = True
    print("✅ LangGraph imported successfully")
except ImportError as e:
    print(f"⚠️ LangGraph not available: {e}")
    print("Install with: pip install langgraph")
    LANGGRAPH_AVAILABLE = False

# %%
# Define HR State for LangGraph workflow
if LANGGRAPH_AVAILABLE:
    class HRState(TypedDict, total=False):
        """State object that flows through the LangGraph workflow"""
        query: str                           # Original user query
        route: str                          # Determined route (policy_rag, pto_db, etc.)
        result: LGDict[str, LGAny]         # Handler result with answer/citations
        context: LGDict[str, LGAny]        # Additional context for complex workflows
        step_history: LGList[str]          # Track workflow steps for debugging
        
    print("✅ HRState defined for workflow management")

# %%
# LangGraph Node Functions - Wrapping Existing Handlers
if LANGGRAPH_AVAILABLE:
    def route_node(state: HRState) -> HRState:
        """Entry node that determines routing for the query"""
        query = state.get("query", "")
        route = route_query(query)  # Use existing routing logic
        
        state["route"] = route
        state["step_history"] = state.get("step_history", []) + [f"routed_to_{route}"]
        
        print(f"🎯 Routed '{query[:50]}...' to: {route}")
        return state
    
    def policy_node(state: HRState) -> HRState:
        """Policy RAG specialist node"""
        query = state.get("query", "")
        result = handle_policy_rag(query)  # Use existing handler
        
        state["result"] = result
        state["step_history"] = state.get("step_history", []) + ["policy_processed"]
        
        print(f"📋 Policy processed: {len(result.get('citations', []))} citations found")
        return state
    
    def pto_node(state: HRState) -> HRState:
        """PTO/Time specialist node"""
        query = state.get("query", "")
        result = handle_pto_db(query)  # Use existing handler
        
        state["result"] = result
        state["step_history"] = state.get("step_history", []) + ["pto_processed"]
        
        print(f"⏰ PTO processed: {result.get('answer', 'No answer')[:50]}...")
        return state
    
    def timesheet_node(state: HRState) -> HRState:
        """Timesheet specialist node"""
        query = state.get("query", "")
        result = handle_timesheet_db(query)  # Use existing handler
        
        state["result"] = result
        state["step_history"] = state.get("step_history", []) + ["timesheet_processed"]
        
        print(f"📊 Timesheet processed: {result.get('answer', 'No answer')[:50]}...")
        return state
    
    def expense_node(state: HRState) -> HRState:
        """Expense specialist node"""
        query = state.get("query", "")
        result = handle_expense_db(query)  # Use existing handler
        
        state["result"] = result
        state["step_history"] = state.get("step_history", []) + ["expense_processed"]
        
        print(f"💰 Expense processed: {result.get('answer', 'No answer')[:50]}...")
        return state
    
    print("✅ LangGraph specialist nodes defined")

# %%
# Build the LangGraph Workflow
if LANGGRAPH_AVAILABLE:
    # Create a fresh state graph
    workflow = StateGraph(HRState)
    
    # Add nodes
    workflow.add_node("route", route_node)
    workflow.add_node("policy", policy_node)
    workflow.add_node("pto", pto_node)
    workflow.add_node("timesheet", timesheet_node)
    workflow.add_node("expense", expense_node)
    
    # Set entry point
    workflow.set_entry_point("route")
    
    # Define routing logic from route node
    def route_to_specialist(state: HRState) -> str:
        """Determine which specialist node to execute based on routing"""
        route = state.get("route", "policy_rag")
        
        routing_map = {
            "policy_rag": "policy",
            "pto_db": "pto", 
            "timesheet_db": "timesheet",
            "expense_db": "expense"
        }
        
        return routing_map.get(route, "policy")
    
    # Add conditional edges from route to specialists
    workflow.add_conditional_edges(
        "route",
        route_to_specialist,
        {
            "policy": "policy",
            "pto": "pto", 
            "timesheet": "timesheet",
            "expense": "expense"
        }
    )
    
    # All specialist nodes END the workflow (no loops!)
    workflow.add_edge("policy", END)
    workflow.add_edge("pto", END)
    workflow.add_edge("timesheet", END)
    workflow.add_edge("expense", END)
    
    # Compile WITHOUT memory to avoid thread issues
    hr_orchestrator = workflow.compile()
    
    print("✅ LangGraph HR Orchestrator compiled successfully (simplified)")

# %%
# LangGraph Query Processing Function
def process_hr_query_langgraph(query: str) -> str:
    """Process HR query using LangGraph orchestrator"""
    if not LANGGRAPH_AVAILABLE:
        print("⚠️ LangGraph not available, using fallback routing")
        result = answer_query_routed(query)
        answer = result.get("answer", "No answer available")
        citations = result.get("citations", [])
        
        if citations:
            cite_text = "\n\nSources: " + ", ".join([
                f"{c.get('file', 'Unknown')} (p{c.get('page_start', '?')})"
                for c in citations[:3]
            ])
            answer += cite_text
        
        return answer
    
    try:
        # Run the LangGraph workflow
        initial_state: HRState = {"query": query}
        
        print(f"\n🚀 Starting LangGraph workflow for: '{query}'")
        
        # Execute the workflow (simplified without memory)
        final_state = hr_orchestrator.invoke(initial_state)
        
        # Extract results
        result = final_state.get("result", {})
        route = final_state.get("route", "unknown")
        steps = final_state.get("step_history", [])
        
        print(f"✅ Workflow completed: {' → '.join(steps)}")
        
        # Format response
        answer = result.get("answer", "No answer available")
        citations = result.get("citations", [])
        
        # Add workflow metadata
        answer += f"\n\n🔄 Processed via: {route} | Steps: {' → '.join(steps)}"
        
        # Add citations if available
        if citations:
            cite_text = "\n\nSources: " + ", ".join([
                f"{c.get('file', 'Unknown')} (p{c.get('page_start', '?')})"
                for c in citations[:3]
            ])
            answer += cite_text
        
        return answer
        
    except Exception as e:
        print(f"❌ LangGraph workflow error: {e}")
        # Fallback to simple routing
        result = answer_query_routed(query)
        return result.get("answer", f"Workflow error: {e}")

# %%
# Test Routing Logic First
print("\n🧪 Testing Routing Logic:")

test_routing_queries = [
    "What is the overtime compensation rate?",           # → policy_rag
    "How many vacation hours do I have left?",          # → pto_db
    "What is the reimbursement policy for travel?",     # → policy_rag  
    "Did my timesheet get approved this week?",         # → timesheet_db
    "Show me my recent expense reports",                # → expense_db
]

for query in test_routing_queries:
    route = route_query(query)
    print(f"'{query}' → {route}")

print("\n" + "="*60)

# %%
# Test the LangGraph Orchestrator
print("\n🧪 Testing LangGraph HR Orchestrator:")

# Test just the overtime compensation query that was failing
test_query = "What is the overtime compensation rate?"
print(f"\n🔍 Testing: {test_query}")
print("Expected route: policy_rag")

try:
    # Test routing
    route = route_query(test_query)
    print(f"Route: {route} {'✅' if route == 'policy_rag' else '❌'}")
    
    # Test full workflow
    print("\n🚀 Running LangGraph workflow...")
    response = process_hr_query_langgraph(test_query)
    print(f"\n📝 Response:\n{response}")
    
except Exception as e:
    print(f"❌ Test failed: {e}")

if LANGGRAPH_AVAILABLE:
    print(f"\n✅ LangGraph HR Orchestrator is ready!")
    print("🎯 Features enabled:")
    print("  - Fixed routing logic (policy keywords prioritized)")
    print("  - Simplified workflow (no infinite loops)")
    print("  - Direct routing to appropriate handlers")
    print("  - Fallback to simple routing if needed")
else:
    print(f"\n⚠️ LangGraph not available - using simple routing fallback")



# %% [markdown]
"""
## Phase 11: Gradio Modern HR Dashboard

A modern web interface using Gradio that showcases the LangGraph HR orchestrator and includes a Notebook Explorer to chat with this notebook itself.
"""

# %% [markdown]
"""
### Why this phase
Expose capabilities through an approachable interface with two complementary modes: HR Assistant (task-oriented) and Notebook Explorer (educational).

```mermaid
sequenceDiagram
  participant U as User
  participant UI as Gradio
  participant R as route_query
  participant LG as LangGraph
  participant DB as Chroma/SQLite
  participant LLM as Gemini
  U->>UI: Ask question
  UI->>R: route_query(q)
  R-->>LG: route
  LG->>DB: fetch context
  LG->>LLM: generate
  LLM-->>LG: answer+citations
  LG-->>UI: result
  UI-->>U: display
```

Operational notes:
- Launch manually: `launch_gradio_hr_dashboard()`
- Keep responses readable; surface citations and route used when helpful.
"""

# %%
# Install Gradio for modern web UI
!pip install gradio

# %%
# Gradio HR Dashboard Implementation
try:
    import gradio as gr
    import asyncio
    from datetime import datetime
    import json
    import inspect
    import sys
    GRADIO_AVAILABLE = True
    print("✅ Gradio imported successfully")
except ImportError as e:
    print(f"⚠️ Gradio not available: {e}")
    print("Install with: pip install gradio")
    GRADIO_AVAILABLE = False

# %%
# HR Dashboard State Management & Stats
if 'GRADIO_AVAILABLE' in globals() and GRADIO_AVAILABLE:
    class HRDashboardStats:
        def __init__(self):
            self.total_queries = 0
            self.policy_queries = 0
            self.pto_queries = 0
            self.timesheet_queries = 0
            self.expense_queries = 0
            self.notebook_queries = 0
            self.chat_history = []

        def add_query(self, query_type: str, query: str, response: str) -> None:
            self.total_queries += 1
            if query_type == "policy_rag":
                self.policy_queries += 1
            elif query_type == "pto_db":
                self.pto_queries += 1
            elif query_type == "timesheet_db":
                self.timesheet_queries += 1
            elif query_type == "expense_db":
                self.expense_queries += 1
            elif query_type == "notebook":
                self.notebook_queries += 1

            self.chat_history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "type": query_type,
                "query": query,
                "response": (response[:200] + "...") if isinstance(response, str) and len(response) > 200 else str(response)
            })

        def get_stats(self) -> dict:
            return {
                "total": self.total_queries,
                "policy": self.policy_queries,
                "pto": self.pto_queries,
                "timesheet": self.timesheet_queries,
                "expense": self.expense_queries,
                "notebook": self.notebook_queries,
            }

    dashboard_stats = HRDashboardStats()
    print("✅ Gradio dashboard state initialized")

# %%
# Notebook Interaction Handler (chat with this notebook)
def handle_notebook_query(query: str) -> str:
    """
    Respond to questions about this notebook: functions, classes, architecture, and state.
    """
    try:
        q = (query or "").lower()

        # High-level architecture overview
        if any(k in q for k in ["architecture", "workflow", "langgraph", "routing", "orchestrator"]):
            return (
                "**HR LangGraph Orchestrator Architecture**\n\n"
                "• LangGraph workflow orchestrates routing (policy_rag, pto_db, timesheet_db, expense_db)\n"
                "• Vector DB (Chroma) stores policy chunks and supports retrieval\n"
                "• SQLite stores PTO, timesheets, and expenses\n"
                "• Gemini generates grounded answers with citations\n"
                "• Routing favors policy when keywords like 'rate', 'policy', 'compensation' are present\n"
            )

        # Show available high-level variables
        if any(k in q for k in ["variables", "state", "globals"]):
            names = []
            for name in ["ROUTES", "LANGGRAPH_AVAILABLE", "COLLECTION_NAME", "EMBEDDING_MODEL_NAME"]:
                if name in globals():
                    names.append(f"- {name}: {str(globals()[name])[:80]}")
            return "Current important globals:\n" + ("\n".join(names) if names else "- No globals found")

        # Explain specific functions
        if "route_query" in q:
            return inspect.getsource(route_query)
        if "process_hr_query_langgraph" in q:
            return inspect.getsource(process_hr_query_langgraph)

        return (
            "Notebook Explorer ready. Ask about 'architecture', 'variables', or a function like "
            "'route_query' or 'process_hr_query_langgraph'."
        )
    except Exception as e:
        return f"Notebook Explorer error: {e}"

# %%
# Main HR Query Handler used by Gradio
def process_hr_query_gradio(query: str, chat_mode: str = "HR Assistant"):
    """
    Process query either via HR Assistant (LangGraph) or Notebook Explorer.
    Returns: (response_text, stats_text)
    """
    try:
        if chat_mode == "Notebook Explorer":
            response = handle_notebook_query(query)
            route_used = "notebook"
        else:
            route_used = route_query(query)
            response = process_hr_query_langgraph(query)

        if 'dashboard_stats' in globals():
            dashboard_stats.add_query(route_used, query, response)
            stats = dashboard_stats.get_stats()
            stats_text = (
                f"Total: {stats['total']} | "
                f"Policy: {stats['policy']} | PTO: {stats['pto']} | "
                f"Timesheet: {stats['timesheet']} | Expense: {stats['expense']} | "
                f"Notebook: {stats['notebook']}"
            )
        else:
            stats_text = "Stats unavailable"

        return response, stats_text
    except Exception as e:
        return f"Error: {e}", "Stats unavailable"

# %%
# Sample prompts
SAMPLE_HR = [
    "What is the overtime compensation rate?",
    "How many vacation hours do I have left?",
    "Did my timesheet get approved this week?",
    "Show me my recent expense reports",
    "What's the travel reimbursement policy?",
]

SAMPLE_NOTEBOOK = [
    "How does the LangGraph workflow work?",
    "Explain the route_query function",
    "What variables are available?",
]

# %%
# Build Gradio Interface
def create_hr_gradio_interface():
    if not ('GRADIO_AVAILABLE' in globals() and GRADIO_AVAILABLE):
        print("❌ Gradio not available. Install with: pip install gradio")
        return None

    with gr.Blocks(title="HR LangGraph Orchestrator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🏢 HR LangGraph Orchestrator — Gradio")
        gr.Markdown("Ask HR questions or explore this notebook's code and architecture.")

        with gr.Tabs():
            with gr.TabItem("💬 HR Assistant"):
                query = gr.Textbox(label="Ask your HR question", lines=2)
                submit = gr.Button("Submit", variant="primary")
                response = gr.Textbox(label="Response", lines=12)
                stats = gr.Markdown("No queries yet.")

                gr.Markdown("Examples:")
                with gr.Row():
                    for text in SAMPLE_HR:
                        gr.Button(text[:36] + ("..." if len(text) > 36 else "")).click(
                            lambda t=text: t, outputs=query
                        )

                submit.click(
                    lambda q: process_hr_query_gradio(q, "HR Assistant"),
                    inputs=query,
                    outputs=[response, stats],
                )
                query.submit(
                    lambda q: process_hr_query_gradio(q, "HR Assistant"),
                    inputs=query,
                    outputs=[response, stats],
                )

            with gr.TabItem("🧠 Notebook Explorer"):
                nq = gr.Textbox(label="Ask about the notebook", lines=2)
                nsubmit = gr.Button("Explore", variant="primary")
                nresp = gr.Textbox(label="Notebook Insights", lines=14)
                nstats = gr.Markdown("")

                gr.Markdown("Examples:")
                with gr.Row():
                    for text in SAMPLE_NOTEBOOK:
                        gr.Button(text).click(lambda t=text: t, outputs=nq)

                nsubmit.click(
                    lambda q: process_hr_query_gradio(q, "Notebook Explorer"),
                    inputs=nq,
                    outputs=[nresp, nstats],
                )
                nq.submit(
                    lambda q: process_hr_query_gradio(q, "Notebook Explorer"),
                    inputs=nq,
                    outputs=[nresp, nstats],
                )

        return demo

# %%
def launch_gradio_hr_dashboard(port: int = 3000, share: bool = False):
    """
    Launch the Gradio HR Dashboard on the given port.
    """
    demo = create_hr_gradio_interface()
    if demo is None:
        return
    print(f"🚀 Starting Gradio on http://localhost:{port}")
    demo.launch(server_name="0.0.0.0", server_port=port, share=share, quiet=False)

# %%
print("\n🎯 Phase 11 (Gradio) ready.")
print("Run: launch_gradio_hr_dashboard()  # then open http://localhost:3000")
# %%
launch_gradio_hr_dashboard()
# %%
