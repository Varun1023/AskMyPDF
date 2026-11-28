"""
AskMyPDF - AI-Powered PDF Chatbot
=================================
Main Streamlit application (user interface + application flow).

How the app works (RAG = Retrieval-Augmented Generation):
1. The user uploads a PDF.
2. We extract the text page by page         -> utils/pdf_reader.py
3. We split the text into small chunks and
   keep the page number of every chunk      -> utils/text_processor.py
4. We convert chunks to embeddings and store
   them in a FAISS index                    -> utils/embeddings.py
5. For every question we find the most similar chunks and ask an AI model
   (Gemini online, or Ollama locally) to answer
   ONLY from those chunks                   -> utils/chatbot.py

Run with:  streamlit run app.py
"""

import gc
import hashlib
import html
from pathlib import Path
from textwrap import dedent

import streamlit as st
from dotenv import load_dotenv

# st.set_page_config() must be the first Streamlit command in the script.
st.set_page_config(
    page_title="AskMyPDF - AI-Powered PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Our own modules (imported after set_page_config on purpose)
from utils.pdf_reader import PDFReadError, extract_pages
from utils.text_processor import split_pages_into_chunks
from utils.embeddings import build_faiss_index, load_embedding_model, search_index
from utils.chatbot import ChatbotError, generate_answer, get_ai_status

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")  # local only: loads GEMINI_API_KEY etc. (online, Streamlit secrets are used)

TOP_K = 4  # how many chunks we retrieve for every question
HISTORY_LIMIT = 6  # how many earlier messages we send to the AI model as context
MAX_PDF_PAGES = 200  # keeps processing fast and memory use low on free hosting

SUGGESTED_QUESTIONS = [
    "What is this document about?",
    "What are the main topics covered?",
    "What are the key points mentioned on the first pages?",
    "Are there any important dates, names or numbers?",
]


# ----------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Show a block of custom HTML (removes extra indentation first)."""
    st.markdown(dedent(markup).strip(), unsafe_allow_html=True)


def load_css() -> None:
    """Load the custom styles for the selected theme."""
    css_file = BASE_DIR / "assets" / "style.css"
    if css_file.exists():
        css = css_file.read_text(encoding="utf-8")
        if st.session_state.theme == "dark":
            dark_css_file = BASE_DIR / "assets" / "dark_theme.css"
            if dark_css_file.exists():
                css += "\n" + dark_css_file.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def format_size(num_bytes: int) -> str:
    """Convert a file size in bytes to a readable text like '2.4 MB'."""
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


# ----------------------------------------------------------------------
# Session state (Streamlit forgets variables on every rerun,
# so everything we need to remember is stored in st.session_state)
# ----------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "messages": [],          # chat history: list of dicts
        "pdf_name": None,        # file name of the uploaded PDF
        "pdf_hash": None,        # fingerprint of the PDF (to avoid reprocessing)
        "pdf_size": 0,           # file size in bytes
        "page_count": 0,         # number of pages
        "chunks": [],            # list of {"text": ..., "page": ...}
        "faiss_index": None,     # the FAISS search index
        "pending_question": None,  # question chosen from the suggestions
        "uploader_key": 0,       # changing this key resets the upload box
        "theme": "light",        # selected visual theme
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_chat() -> None:
    """Remove the chat history but keep the PDF."""
    st.session_state.messages = []


def reset_app() -> None:
    """Forget the current PDF and chat so a new PDF can be uploaded."""
    st.session_state.messages = []
    st.session_state.pdf_name = None
    st.session_state.pdf_hash = None
    st.session_state.pdf_size = 0
    st.session_state.page_count = 0
    st.session_state.chunks = []
    st.session_state.faiss_index = None
    st.session_state.pending_question = None
    st.session_state.uploader_key += 1  # gives us a fresh, empty upload box
    gc.collect()  # free the memory used by the old index


def ask_suggested(question: str) -> None:
    """Button callback: remember which suggested question was clicked."""
    st.session_state.pending_question = question


def toggle_theme() -> None:
    """Switch between the light and dark themes."""
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


# ----------------------------------------------------------------------
# PDF processing
# ----------------------------------------------------------------------
def process_pdf(uploaded_file) -> bool:
    """
    Read the PDF, split it into chunks and build the FAISS index.
    Returns True when the PDF is ready, False if something went wrong.
    """
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    # Same PDF as before? Then there is nothing to do.
    if st.session_state.pdf_hash == file_hash:
        return True

    try:
        with st.status("Processing your PDF...", expanded=True) as status:
            st.write("📖 Reading pages from the PDF...")
            pages = extract_pages(file_bytes, max_pages=MAX_PDF_PAGES)

            st.write("✂️ Splitting the text into chunks...")
            chunks = split_pages_into_chunks(pages)

            st.write("🧠 Creating embeddings and the search index (the first run may take a minute)...")
            model = load_embedding_model()
            index = build_faiss_index(chunks, model)

            status.update(label="Your PDF is ready!", state="complete", expanded=False)
    except PDFReadError as error:
        st.error(f"❌ {error}")
        return False
    except Exception as error:  # any unexpected problem
        st.error(f"❌ Something went wrong while processing the PDF: {error}")
        return False

    # Save everything in session state (a new PDF always starts a fresh chat)
    st.session_state.pdf_name = uploaded_file.name
    st.session_state.pdf_hash = file_hash
    st.session_state.pdf_size = len(file_bytes)
    st.session_state.page_count = len(pages)
    st.session_state.chunks = chunks
    st.session_state.faiss_index = index
    st.session_state.messages = []
    return True


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        render_html("""
        <div class="brand">
            <div class="brand-logo">📄</div>
            <div>
                <div class="brand-name">AskMyPDF</div>
                <div class="brand-tag">AI-powered PDF chatbot</div>
            </div>
        </div>
        """)

        theme_label = "🌙 Dark theme" if st.session_state.theme == "light" else "☀️ Light theme"
        st.button(theme_label, key="theme_toggle", on_click=toggle_theme)

        if st.session_state.pdf_hash:
            # ----- Document information -----
            name = html.escape(st.session_state.pdf_name)
            render_html(f"""
            <div class="doc-card">
                <div class="doc-label">CURRENT DOCUMENT</div>
                <div class="doc-name">📄 {name}</div>
                <div class="doc-stats">
                    <div><b>{st.session_state.page_count}</b><span>Pages</span></div>
                    <div><b>{len(st.session_state.chunks)}</b><span>Chunks</span></div>
                    <div><b>{format_size(st.session_state.pdf_size)}</b><span>Size</span></div>
                </div>
            </div>
            """)
            st.button("🧹 Clear chat", on_click=clear_chat,
                      disabled=not st.session_state.messages)
            st.button("📤 Upload new PDF", on_click=reset_app)
        else:
            # ----- How it works -----
            render_html("""
            <div class="side-heading">How it works</div>
            <div class="step-item"><div class="step-num">1</div><div>Upload a text-based PDF document</div></div>
            <div class="step-item"><div class="step-num">2</div><div>We read it and build a smart search index</div></div>
            <div class="step-item"><div class="step-num">3</div><div>Ask questions and get answers with page references</div></div>
            """)

        st.divider()

        # ----- AI provider status (the API key itself is never shown) -----
        ai = get_ai_status()
        render_html('<div class="side-heading">AI provider</div>')
        if ai["ready"]:
            render_html(f'<span class="status-pill status-ok">● {html.escape(ai["label"])} ready</span>')
            st.caption(f"Model: {ai['model']}")
        else:
            render_html(f'<span class="status-pill status-bad">● {html.escape(ai["label"])} not configured</span>')
            st.caption(ai["problem"])

        render_html('<div class="side-footer">MCA Final Semester Project <br>Build By Varun Gehlot <br>Built with Streamlit, FAISS &amp; Sentence Transformers</div>')


# ----------------------------------------------------------------------
# Welcome screen (shown before a PDF is uploaded)
# ----------------------------------------------------------------------
def render_welcome() -> None:
    render_html("""
    <div class="hero">
    <div> 
        <h1 class="hero-title">Ask anything.<br><span class="gradient-text">Get answers from your PDF.</span></h1>
        <p class="hero-subtitle">Upload a document, ask questions in plain English and get clear answers
        with page references, so you can always verify the source.</p>
    </div>
    </div>
    <div class="upload-section">
    <div class="upload-title">Upload your PDF</div>
    <div class="upload-sub">Text-based PDFs only (scanned images are not supported) · Maximum 50 MB</div>
    </div>
    """)

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
        key=f"uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )

    render_html("""
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Grounded answers</div>
            <div class="feature-text">Answers come only from your document. If the information is not there, the chatbot says so.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">📑</div>
            <div class="feature-title">Page references</div>
            <div class="feature-text">Every answer shows the pages it was taken from, so you can check the original text.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">Smart local search</div>
            <div class="feature-text">Embeddings are created by the app itself. Only the few relevant excerpts are sent to the AI model.</div>
        </div>
    </div>
    """)

    if uploaded_file is not None:
        if process_pdf(uploaded_file):
            st.rerun()  # refresh so the sidebar and chat screen appear


# ----------------------------------------------------------------------
# Chat screen
# ----------------------------------------------------------------------
def render_message_body(message: dict) -> None:
    """Show the content of one chat message (used inside st.chat_message)."""
    if message.get("is_error"):
        st.error(message["content"])
        return

    st.markdown(message["content"])

    pages = message.get("pages")
    if pages:
        pills = "".join(f'<span class="page-pill">Page {p}</span>' for p in pages)
        render_html(f'<div class="sources"><span class="sources-label">Sources</span>{pills}</div>')


def render_history() -> None:
    for message in st.session_state.messages:
        avatar = "🙂" if message["role"] == "user" else "✨"
        with st.chat_message(message["role"], avatar=avatar):
            render_message_body(message)


def render_suggestions() -> None:
    render_html("""
    <div class="ready-card">
        <b>Your PDF is ready!</b> Type a question below, or start with one of these suggestions.
    </div>
    """)
    columns = st.columns(2)
    for i, question in enumerate(SUGGESTED_QUESTIONS):
        with columns[i % 2]:
            st.button(question, key=f"suggestion_{i}", on_click=ask_suggested, args=(question,),
                      disabled=not get_ai_status()["ready"])


def handle_question(question: str) -> None:
    """Search the PDF, ask the AI model and save the answer in the chat history."""
    # Chat history sent to the AI model (earlier messages only, errors excluded)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if not m.get("is_error")
    ][-HISTORY_LIMIT:]

    # Show the user's question immediately
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🙂"):
        st.markdown(question)

    # Find the answer
    with st.chat_message("assistant", avatar="✨"):
        with st.spinner("Searching the document and thinking..."):
            try:
                model = load_embedding_model()
                retrieved = search_index(
                    question,
                    st.session_state.faiss_index,
                    st.session_state.chunks,
                    model,
                    top_k=TOP_K,
                )
                result = generate_answer(question, retrieved, history)
                reply = {
                    "role": "assistant",
                    "content": result["answer"],
                    "pages": result["pages"],
                }
            except ChatbotError as error:
                reply = {"role": "assistant", "content": str(error), "is_error": True}
            except Exception as error:
                reply = {
                    "role": "assistant",
                    "content": f"Something unexpected went wrong: {error}",
                    "is_error": True,
                }

    st.session_state.messages.append(reply)
    st.rerun()  # redraw the page so the sidebar and history are up to date


def render_chat() -> None:
    render_html(f"""
    <div class="chat-header">
        <div class="chat-title">Chat with your document</div>
        <div class="chat-sub">📄 {html.escape(st.session_state.pdf_name)}</div>
    </div>
    """)

    ai = get_ai_status()
    api_ready = ai["ready"]
    if not api_ready:
        st.warning(ai["problem"])

    typed_question = st.chat_input("Ask a question about your PDF...", disabled=not api_ready)

    # A question can come from the chat box or from a suggestion button
    question = st.session_state.pending_question or typed_question
    st.session_state.pending_question = None

    render_history()

    if not st.session_state.messages and not question:
        render_suggestions()

    if question:
        handle_question(question)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    init_session_state()
    load_css()
    render_sidebar()

    if st.session_state.pdf_hash:
        render_chat()
    else:
        render_welcome()


main()
