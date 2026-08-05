# ResuMatch

A production-shaped resume-to-job matching engine combining **RAG retrieval** and a **QLoRA fine-tuned LLM**, built end-to-end on free-tier tools.

Given a resume and a job description, ResuMatch:
1. Retrieves the most semantically similar job postings (FAISS + sentence embeddings)
2. Scores overall fit based on retrieval similarity
3. Generates an improved, quantified rewrite of the resume text using a fine-tuned LLM

## Architecture

```
Resume + JD  →  FastAPI  →  ┌─ Retrieval (FAISS + LangChain) ─┐
                             │                                  ├─→ Combined response
                             └─ Generation (fine-tuned Phi-3) ──┘
                                (hosted on a HF Space, called remotely)
```

- **Backend**: FastAPI, API-key authenticated
- **Retrieval**: FAISS vector search over job postings, using `sentence-transformers/all-MiniLM-L6-v2`
- **Fine-tuned model**: `microsoft/Phi-3-mini-4k-instruct` + QLoRA adapter, trained on Google Colab (free T4 GPU), tracked via MLflow
- **Model hosting**: deployed as a Hugging Face Space (Gradio), called from FastAPI via `gradio_client`
- **Frontend**: Streamlit demo UI

## Project Status

- [x] **Step 1** — FastAPI skeleton, config, auth, health checks
- [x] **Step 2** — FAISS retrieval layer over sample job postings
- [x] **Step 3** — QLoRA fine-tuning of Phi-3-mini on Colab, adapter pushed to Hugging Face Hub
- [x] **Step 4** — Fine-tuned model deployed as a live Hugging Face Space
- [x] **Step 5** — Full integration: `/v1/match` combines retrieval + generation into one response
- [ ] **Step 6** — Streamlit frontend (in progress)
- [ ] Automated tests for `/v1/match`
- [ ] CI/CD, observability, production hardening (see architecture doc)

## Project Structure

```
resumatch/
├── app/
│   ├── main.py          # FastAPI app + routes (/health, /ready, /match)
│   ├── config.py        # env-based settings
│   ├── schemas.py       # Pydantic request/response contracts
│   ├── retrieval.py     # FAISS-based job matching
│   ├── inference.py     # calls the deployed fine-tuned model (HF Space)
│   └── scoring.py       # combines retrieval + inference into final response
├── tests/
│   ├── test_health.py
│   └── test_retrieval.py
├── data/
│   └── processed/
│       ├── sample_jobs.json       # job postings used to build the FAISS index
│       └── rewrite_pairs.json     # training data for fine-tuning
├── scripts/
│   └── build_index.py   # builds the FAISS index from job postings
├── models/
│   └── job_index/       # saved FAISS index (git-ignored)
├── streamlit_app.py      # demo frontend
├── requirements.txt
├── .env.example
└── .gitignore
```

## External Resources

- **Fine-tuned adapter**: [huggingface.co/maneeshaclement/resumatch-phi3-lora](https://huggingface.co/maneeshaclement/resumatch-phi3-lora)
- **Live inference Space**: [huggingface.co/spaces/maneeshaclement/resumatch-inference](https://huggingface.co/spaces/maneeshaclement/resumatch-inference)

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env
```

## Running the API

```bash
uvicorn app.main:app --reload
```

Visit `http://127.0.0.1:8000/docs` for interactive API docs.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/v1/match \
  -H "x-api-key: dev-only-key-change-me" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Worked on a Python project involving data analysis and backend development",
    "job_description": "Looking for a backend engineer with Python and FastAPI experience"
  }'
```

### Example response

```json
{
  "fit_score": 0.52,
  "missing_skills": ["Data Scientist", "Full Stack Developer"],
  "rewrite_suggestions": ["Developed a Python-based data analysis and backend system for a large-scale e-commerce platform, utilizing Pandas, NumPy, and Django frameworks."],
  "model_version": "phi3-mini-qlora-v1",
  "request_id": "3de45c47-6f41-4b98-96a1-9a194693447a"
}
```

## Running the Streamlit demo

Requires the FastAPI server running in a separate terminal first.

```bash
streamlit run streamlit_app.py
```

Opens at `http://localhost:8501`.

## Running tests

```bash
pytest tests/ -v
```

## Rebuilding the FAISS index

If job posting data changes:

```bash
python scripts/build_index.py
```

## Notes on the fine-tuned model

- Base model: `microsoft/Phi-3-mini-4k-instruct`
- Fine-tuning method: QLoRA (4-bit quantization, LoRA rank 16, alpha 32)
- Training data: 30 hand-curated (resume bullet → improved rewrite) pairs
- Trained on a free Google Colab T4 GPU; experiment tracked via MLflow
- Adapter size: ~101MB (vs. ~7.6GB for the full base model)
- Inference runs remotely on a free Hugging Face Space (CPU), called via `gradio_client`