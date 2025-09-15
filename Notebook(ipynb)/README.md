### Time and Expense Monitoring — Notebook README

#### Overview
This notebook demonstrates an end-to-end Time and Expense Monitoring assistant:
- PDF policy ingestion → chunking → embeddings → Chroma vector store
- HR data (employees, PTO, timesheets, expenses) via SQLite
- Agentic orchestration with LangGraph (router + specialist nodes)
- Gradio UI (HR Assistant + Notebook Explorer)

Main notebook: `notebook_bundle/Time_and_Expense_HR_Monitoring.py`

#### Minimal requirements
- Python 3.9–3.11
- pip packages:
```bash
pip install PyPDF2 sentence-transformers numpy chromadb google-generativeai gradio langgraph
```

Optional environment variables:
- `GOOGLE_API_KEY`: for Gemini (if not configured in code)
- `LLAMA_CLOUD_API_KEY` or `LLAMA_PARSE_API_KEY`: not required for the PyPDF2 flow (printed for transparency)

#### File structure (relevant to this notebook)
```text
RAG-Time_Expense_HR/
  Policy_Files/                        # input PDFs (place your policy files here)
  data/                                # created at runtime; stores hr.db (SQLite)
  vector_db_simple/                    # created at runtime; Chroma persistent store
  notebook_bundle/
    Time_and_Expense_HR_Monitoring.py  # the main, phase-based educational notebook
    complete_Solution_Design.mmd       # design reference (architecture)
    README.md                          # this file
    requirements_notebook.txt          # minimal dependencies for the notebook
```

#### Quick start
1) Place PDFs in `Policy_Files/`
2) Run the notebook cells top-to-bottom
3) Launch the UI:
```python
launch_gradio_hr_dashboard()  # open http://localhost:3000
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
- Gradio UI default port: `3000` (change via `launch_gradio_hr_dashboard(port=XXXX)`)
- SQLite path: `data/hr.db`
- Chroma persist directory: `vector_db_simple/`
- Collection name: `hr_policies_notebook`

#### Troubleshooting
- PDFs not found: ensure files exist in `Policy_Files/`
- Port `3000` busy: `launch_gradio_hr_dashboard(port=3001)`
- Empty embeddings/store: confirm parsing (Phase 2) created `DOC_PAGES`, embeddings ran (Phase 4)
- Gemini errors: verify `google-generativeai` installed and `GOOGLE_API_KEY` set


