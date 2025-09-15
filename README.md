### Time and Expense Monitoring — Repository Guide

#### Overview
This project demonstrates an end-to-end Time and Expense Monitoring assistant:
- PDF policy ingestion → chunking → embeddings → Chroma vector store
- HR data (employees, PTO, timesheets, expenses) via SQLite
- Agentic orchestration with LangGraph (router + specialist nodes)
- Gradio UI (HR Assistant + Notebook Explorer)

Main notebook: `notebooks/Time_and_Expense_HR_Monitoring.ipynb` (client-facing with saved outputs)
Supporting module(s): `src/Time_and_Expense_HR_Monitoring.py`

#### Minimal requirements
- Python 3.9–3.11
- pip packages:
```bash
pip install PyPDF2 sentence-transformers numpy chromadb google-generativeai gradio langgraph
```

Optional environment variables:
- `GOOGLE_API_KEY`: for Gemini (if not configured in code)
- `LLAMA_CLOUD_API_KEY` or `LLAMA_PARSE_API_KEY`: optional; printed for transparency

#### Repository structure
```text
Time_and_Expense_HR/
  docs/
    policies/                         # input PDFs (place policy files here)
  notebooks/
    Time_and_Expense_HR_Monitoring.ipynb  # main notebook (with outputs)
    complete_Solution_Design.mmd          # design reference (Mermaid source)
    requirements.txt                      # notebook-only deps (optional)
  src/
    Time_and_Expense_HR_Monitoring.py     # reusable logic imported by the notebook
  data/                                   # runtime artifacts (SQLite db)
    hr.db
  vector_db_simple/                       # Chroma persistent directory
  requirements.txt                        # root deps (optional)
  README.md
```

#### Mermaid: repository map
```mermaid
flowchart TB
  A[docs/policies<br/>PDF policies] -->|ingest/parse| B[notebooks/Time_and_Expense_HR_Monitoring.ipynb]
  B -->|imports| C[src/Time_and_Expense_HR_Monitoring.py]
  B -->|embeddings| D[vector_db_simple<br/>Chroma store]
  B -->|SQLite| E[data/hr.db]
  B -->|design| F[notebooks/complete_Solution_Design.mmd]
```

#### Quick start
1) Place PDFs in `docs/policies/`
2) Open and run `notebooks/Time_and_Expense_HR_Monitoring.ipynb` top-to-bottom, then Save so outputs persist
3) Launch the UI:
```python
launch_gradio_hr_dashboard()  # opens http://localhost:3000
```
4) Or test directly:
```python
process_hr_query_langgraph("What is the travel reimbursement policy?")
```

#### Phases (what you’ll see)
- Phase 0: Config and input validation
- Phase 2–3: Parsing and token-aware chunking
- Phase 4: Embeddings (Sentence-Transformers)
- Phase 5: Vector store (Chroma)
- Phase 6–7: Retrieval + Gemini answer generation (with citations)
- Phase 8: SQLite HR database (employees, PTO, timesheets, expenses)
- Phase 9: Router + handlers
- Phase 10: LangGraph orchestrator
- Phase 11: Gradio UI (HR Assistant + Notebook Explorer)

#### Ports and paths
- Gradio UI default port: `3000` (override via `launch_gradio_hr_dashboard(port=XXXX)`)
- SQLite path: `data/hr.db`
- Chroma persist directory: `vector_db_simple/`
- Collection name: `hr_policies_notebook`

#### Mermaid: high-level data flow
```mermaid
sequenceDiagram
  participant User
  participant Notebook as Notebook.ipynb
  participant Parser as PDF Parser
  participant Embed as Embeddings
  participant Chroma as Chroma DB
  participant SQLite as SQLite (hr.db)

  User->>Notebook: Run phases 0..11
  Notebook->>Parser: Parse docs/policies/*.pdf
  Parser-->>Notebook: Pages/Chunks
  Notebook->>Embed: Compute sentence-transformer embeddings
  Embed-->>Chroma: Upsert vectors
  Notebook->>SQLite: Create/seed HR tables
  User->>Notebook: Query (policy / HR data)
  Notebook->>Chroma: Retrieve relevant chunks
  Notebook->>SQLite: Fetch HR facts
  Notebook-->>User: Answer + citations
```

#### Troubleshooting
- PDFs not found: ensure files exist in `docs/policies/`
- Port `3000` busy: `launch_gradio_hr_dashboard(port=3001)`
- Empty embeddings/store: confirm parsing (Phase 2) created `DOC_PAGES`, and embeddings ran (Phase 4)
- Gemini errors: verify `google-generativeai` installed and `GOOGLE_API_KEY` set

