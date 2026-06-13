from __future__ import annotations

import shutil
from pathlib import Path

import streamlit as st

from src.config import GEMINI_API_KEY, TOP_K, UPLOAD_DIR
from src.faiss_store import FaissStore
from src.generator import GeminiGenerator
from src.grounding_checker import GroundingChecker
from src.memo_writer import make_research_memo
from src.pipeline import build_index_from_pdfs

st.set_page_config(
    page_title="CaseLens AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GREEN_UI = """
<style>
    :root {
        --mint-50: #f3fbf6;
        --mint-100: #e3f7ea;
        --mint-200: #c7efd5;
        --mint-300: #95dfb0;
        --green-500: #2f9e5b;
        --green-700: #16713b;
        --green-900: #073b28;
        --ink: #17352a;
        --muted: #5e776b;
        --card: rgba(255, 255, 255, 0.86);
        --border: rgba(47, 158, 91, 0.18);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(199, 239, 213, 0.95), transparent 34%),
            linear-gradient(135deg, #f7fff9 0%, #eefaf2 42%, #dff4e8 100%);
        color: var(--ink);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #073b28 0%, #0d4d31 42%, #126c3f 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.10);
    }

    section[data-testid="stSidebar"] * {
        color: #f7fff9 !important;
    }

    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stFileUploader label {
        color: #ecfff3 !important;
        font-weight: 650;
    }

    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.11);
        border: 1.4px dashed rgba(218, 255, 230, 0.80);
        border-radius: 18px;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    .hero-card {
        padding: 2rem 2.2rem;
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(7, 59, 40, 0.96), rgba(22, 113, 59, 0.92));
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: 0 22px 55px rgba(7, 59, 40, 0.20);
        margin-bottom: 1.2rem;
    }

    .hero-eyebrow {
        color: #b9f5c9;
        font-size: 0.86rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .hero-title {
        color: #ffffff;
        font-size: 2.7rem;
        line-height: 1.05;
        font-weight: 850;
        margin: 0;
    }

    .hero-subtitle {
        color: #e4ffed;
        font-size: 1.05rem;
        max-width: 860px;
        margin-top: 0.75rem;
    }

    .metric-row {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin: 1rem 0 1.5rem 0;
    }

    .metric-card {
        padding: 1.05rem 1.15rem;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 22px;
        box-shadow: 0 12px 34px rgba(7, 59, 40, 0.08);
    }

    .metric-value {
        color: var(--green-900);
        font-size: 1.45rem;
        font-weight: 850;
        margin-bottom: 0.12rem;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.84rem;
        font-weight: 650;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 24px;
        border-color: var(--border) !important;
        box-shadow: 0 16px 40px rgba(7, 59, 40, 0.07);
        background: rgba(255, 255, 255, 0.74);
    }

    h1, h2, h3 {
        color: var(--green-900) !important;
        letter-spacing: -0.02em;
    }

    .stTextArea textarea {
        border-radius: 18px !important;
        border: 1.5px solid rgba(47, 158, 91, 0.35) !important;
        background: rgba(255, 255, 255, 0.94) !important;
        color: #163c2b !important;
        box-shadow: 0 8px 22px rgba(7, 59, 40, 0.06);
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 999px !important;
        border: 1px solid rgba(22, 113, 59, 0.22) !important;
        background: linear-gradient(135deg, #2f9e5b 0%, #16713b 100%) !important;
        color: white !important;
        font-weight: 800 !important;
        box-shadow: 0 10px 24px rgba(22, 113, 59, 0.20);
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 28px rgba(22, 113, 59, 0.28);
    }

    div[data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(47, 158, 91, 0.20);
        border-radius: 18px;
        overflow: hidden;
    }

    .source-pill {
        display: inline-block;
        padding: 0.32rem 0.72rem;
        border-radius: 999px;
        background: #e3f7ea;
        color: #0b4f31;
        border: 1px solid rgba(47, 158, 91, 0.22);
        font-size: 0.82rem;
        font-weight: 750;
        margin: 0.2rem 0.35rem 0.2rem 0;
    }

    .footer-note {
        color: var(--muted);
        font-size: 0.86rem;
        margin-top: 1rem;
    }

    /* Readable grounding status cards - fixes bright warning text issue */
    div[data-testid="stAlert"] {
        border-radius: 16px !important;
        border-width: 1.5px !important;
        color: #073b28 !important;
    }

    div[data-testid="stAlert"] * {
        color: #073b28 !important;
        font-weight: 650 !important;
    }

    .grounding-card {
        border-radius: 18px;
        padding: 1rem 1.1rem;
        margin: 0.85rem 0 0.7rem 0;
        border: 1.5px solid;
        box-shadow: 0 10px 24px rgba(7, 59, 40, 0.08);
    }

    .grounding-supported {
        background: #dcfce7;
        border-color: #16a34a;
        color: #064e3b;
    }

    .grounding-partial {
        background: #fef3c7;
        border-color: #d97706;
        color: #3f2f00;
    }

    .grounding-unsupported {
        background: #fee2e2;
        border-color: #dc2626;
        color: #450a0a;
    }

    .grounding-title {
        font-size: 1rem;
        font-weight: 850;
        margin-bottom: 0.25rem;
    }

    .grounding-meta {
        font-size: 0.92rem;
        font-weight: 700;
        opacity: 0.94;
    }


    @media (max-width: 900px) {
        .metric-row {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .hero-title {
            font-size: 2.1rem;
        }
    }
</style>
"""

st.markdown(GREEN_UI, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">Advanced Legal RAG • FAISS • Gemini • Citation Grounding</div>
        <h1 class="hero-title">⚖️ CaseLens AI</h1>
        <div class="hero-subtitle">
            Upload legal PDFs, build a FAISS evidence index, retrieve page-level source chunks,
            generate grounded legal answers, and flag unsupported claims before they enter your memo.
        </div>
    </div>
    <div class="metric-row">
        <div class="metric-card"><div class="metric-value">7+</div><div class="metric-label">Pipeline stages</div></div>
        <div class="metric-card"><div class="metric-value">FAISS</div><div class="metric-label">Vector retrieval</div></div>
        <div class="metric-card"><div class="metric-value">Top-k</div><div class="metric-label">Evidence chunks</div></div>
        <div class="metric-card"><div class="metric-value">3</div><div class="metric-label">Grounding labels</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)



def render_grounding_card(grounding: dict) -> None:
    label = str(grounding.get("label", "unknown")).lower()
    confidence = grounding.get("confidence", "unknown")
    max_source_score = grounding.get("max_source_score", None)
    retrieval_cap = grounding.get("retrieval_confidence_cap", None)

    if label == "supported":
        css_class = "grounding-supported"
        title = "✅ Supported"
    elif label == "partially supported":
        css_class = "grounding-partial"
        title = "⚠️ Partially supported"
    else:
        css_class = "grounding-unsupported"
        title = "❌ Not supported"

    extra = ""
    if max_source_score is not None:
        extra += f" | Max source score: {max_source_score}"
    if retrieval_cap is not None:
        extra += f" | Retrieval cap: {retrieval_cap}"

    st.markdown(
        f"""
        <div class="grounding-card {css_class}">
            <div class="grounding-title">{title}</div>
            <div class="grounding-meta">Confidence: {confidence}{extra}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

store = FaissStore()

with st.sidebar:
    st.markdown("### 🌿 CaseLens Workflow")
    st.caption("Upload → Index → Retrieve → Answer → Verify")

    st.markdown("#### 1. Upload Legal PDFs")
    uploaded_files = st.file_uploader(
        "Upload judgments, pleadings, affidavits, orders, or case notes",
        type=["pdf"],
        accept_multiple_files=True,
    )

    st.markdown("#### 2. Retrieval Settings")
    top_k = st.slider("Top-k source chunks", min_value=3, max_value=10, value=TOP_K)
    mode = st.selectbox("Answer mode", ["Direct Answer", "Legal Argument", "Weakness Finder", "Timeline"])

    build = st.button("Build / Rebuild FAISS Index", type="primary", use_container_width=True)
    clear = st.button("Clear Index", use_container_width=True)

    st.divider()
    if GEMINI_API_KEY:
        st.success("Gemini API key loaded")
    else:
        st.error("Missing GEMINI_API_KEY in .env")

if clear:
    store.clear()
    if UPLOAD_DIR.exists():
        for item in UPLOAD_DIR.iterdir():
            if item.is_file() and item.name != ".gitkeep":
                item.unlink()
    st.success("Index and uploaded files cleared.")

if build:
    if not uploaded_files:
        st.warning("Upload at least one PDF first.")
    else:
        saved_paths = []
        for file in uploaded_files:
            safe_name = Path(file.name).name
            out_path = UPLOAD_DIR / safe_name
            with out_path.open("wb") as f:
                shutil.copyfileobj(file, f)
            saved_paths.append(out_path)

        with st.spinner("Extracting pages, chunking text, embedding chunks, and building FAISS index..."):
            try:
                stats = build_index_from_pdfs(saved_paths)
                st.success(
                    f"Indexed {stats['chunks']} chunks from {stats['documents']} document(s), "
                    f"{stats['pages']} extracted page(s), vector dimension {stats['dimensions']}."
                )
            except Exception as exc:
                st.error(f"Index build failed: {exc}")

left, right = st.columns([0.58, 0.42], gap="large")

with left:
    with st.container(border=True):
        st.header("Ask the document")
        st.caption("Ask for facts, legal arguments, weaknesses, timelines, or source-backed summaries.")
        default_q = "What are the strongest facts supporting the respondent's side?"
        question = st.text_area("Question", value=default_q, height=130)
        ask = st.button("Retrieve + Answer", type="primary", use_container_width=True)

        if ask:
            if not store.exists():
                st.warning("Build the FAISS index first from the sidebar.")
            elif not question.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Retrieving top-k legal evidence chunks from FAISS..."):
                        sources = store.search(question, top_k=top_k)

                    if not sources:
                        st.warning("No relevant source chunks found.")
                    else:
                        generator = GeminiGenerator()
                        checker = GroundingChecker()

                        with st.spinner("Generating source-grounded answer with Gemini..."):
                            answer = generator.answer(question, sources, mode=mode)

                        with st.spinner("Checking grounding and hallucination risk..."):
                            grounding = checker.check(question, answer, sources)

                        st.subheader("Answer")
                        st.write(answer)

                        render_grounding_card(grounding)

                        st.write("**Grounding reason:**", grounding.get("reason", ""))
                        unsupported = grounding.get("unsupported_claims", [])
                        if unsupported:
                            st.write("**Unsupported claims flagged:**")
                            for claim in unsupported:
                                st.write(f"- {claim}")

                        memo = make_research_memo(question, answer, grounding, sources)
                        st.download_button(
                            "Download research memo (.txt)",
                            data=memo,
                            file_name="caselens_research_memo.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

                        st.session_state["last_sources"] = sources
                except Exception as exc:
                    st.error(f"Answer failed: {exc}")

with right:
    with st.container(border=True):
        st.header("Retrieved Sources")
        st.caption("Each source keeps page-level context for citation checking.")
        sources = st.session_state.get("last_sources", [])
        if not sources:
            st.info("Sources will appear here after you ask a question.")
            st.markdown(
                """
                <span class="source-pill">Page citations</span>
                <span class="source-pill">Similarity scores</span>
                <span class="source-pill">Evidence snippets</span>
                """,
                unsafe_allow_html=True,
            )
        else:
            for i, src in enumerate(sources, start=1):
                with st.expander(
                    f"Source {i}: {src['source']} | Page {src['page_start']} | Score {src.get('score', 0):.3f}",
                    expanded=i <= 2,
                ):
                    st.write(src["text"])

st.markdown(
    "<div class='footer-note'>CaseLens AI uses a green legal-tech interface theme: pastel evidence cards, dark green sidebar, and grounded-answer workflow.</div>",
    unsafe_allow_html=True,
)
