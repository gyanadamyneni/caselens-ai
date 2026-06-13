# CaseLens AI — Advanced Legal RAG with FAISS + Citation Verification

CaseLens AI is an advanced legal-document RAG system that indexes uploaded legal PDFs, retrieves top-k evidence chunks with page-level metadata, generates source-grounded answers using Gemini, and checks whether the answer is supported by the retrieved sources.

## Features

- PDF upload for legal documents such as judgments, affidavits, pleadings, orders, and case notes
- Page-wise text extraction using `pypdf`
- Overlapping chunking with page metadata
- Local sentence-transformer embeddings for fast document indexing
- FAISS vector search using cosine-style similarity over normalized vectors
- Gemini-powered legal answer generation
- Source snippets with document name, page number, and retrieval score
- Grounding checker with 3 labels: `supported`, `partially supported`, and `not supported`
- Downloadable legal research memo

## Pipeline

```text
PDF Upload
→ Page-wise Text Extraction
→ Chunking with Page Metadata
→ Local Embeddings
→ FAISS Vector Index
→ Top-k Evidence Retrieval
→ Gemini Answer Generation
→ Grounding / Hallucination Check
→ Downloadable Research Memo
```

## Tech Stack

- Python
- Streamlit
- FAISS
- Sentence Transformers
- Gemini API via `google-genai`
- pypdf
- NumPy / Pandas

## Local Setup

### 1. Create virtual environment

```bash
python -m venv .venv
source .venv/Scripts/activate
```

On PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create `.env`

```bash
cp .env.example .env
```

Then edit `.env` and add your real Gemini API key:

```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-3.5-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### 4. Run locally

```bash
streamlit run app.py
```

## Example Questions

- What are the strongest facts supporting the respondent's side?
- What allegations are not supported by the record?
- Create a timeline of events from the uploaded documents.
- Identify weaknesses in the complainant's argument.
- Draft a legal argument using only the uploaded sources.

## Resume Bullet

Built **CaseLens AI**, an advanced Legal RAG system using FAISS, Sentence Transformers, Gemini API, and Streamlit to index legal PDFs, retrieve top-k evidence chunks with page-level citations, generate source-grounded legal answers, and validate responses through a hallucination/grounding checker.
