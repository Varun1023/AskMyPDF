# 📄 AskMyPDF – AI-Powered PDF Chatbot

AskMyPDF lets you upload a PDF and ask questions about it in plain English.
Answers come **only from your document** and show the **page numbers** they were taken from.
It is built with **Retrieval-Augmented Generation (RAG)**.

> MCA Final Semester Project

---

## Features

- Upload a text-based PDF and see its pages, chunks and size
- Text extraction that keeps page numbers
- Local embeddings (Sentence Transformers) and fast search (FAISS)
- Answers written by **Google Gemini** (free tier, used online) or **Ollama / Llama 3.2** (optional, local)
- Answers **strictly from the PDF** (says so when the answer is not there)
- Page references under every answer
- Chat history using Streamlit session state
- Suggested questions, loading indicators and clear error messages (including quota and service errors)
- Switch between light and dark themes from the sidebar
- Clear chat and upload a new PDF at any time
- No database, no permanent storage – everything stays in memory

## Technology Stack

| Purpose | Technology |
|---|---|
| Interface and hosting | Streamlit / Streamlit Community Cloud |
| PDF text extraction | PyMuPDF |
| Text chunking | LangChain Text Splitters |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, runs on CPU) |
| Vector search | FAISS |
| AI for the deployed app | Google Gemini API (free tier) |
| Optional local AI | Ollama with Llama 3.2 |
| Settings | environment variables / `.env` locally, Streamlit secrets online |

## Project Structure

```
AskMyPDF/
├── app.py                  # Streamlit interface and app flow
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py       # PDF -> text per page
│   ├── text_processor.py   # text -> chunks (with page numbers)
│   ├── embeddings.py       # chunks -> embeddings -> FAISS index + search
│   └── chatbot.py          # settings, Gemini / Ollama calls, error handling
├── assets/
│   ├── style.css           # light theme and shared design
│   └── dark_theme.css      # dark theme overrides
├── .streamlit/
│   ├── config.toml         # light theme and 20 MB upload limit
│   └── secrets.toml.example  # template for Streamlit secrets (never commit the real one)
├── requirements.txt
├── .env.example            # template for local settings
├── .gitignore
└── README.md
```

---

## Choosing the AI provider

The provider is chosen by one setting, `AI_PROVIDER`:

| Value | Where to use it | What it needs |
|---|---|---|
| `gemini` (default) | Online and local | A free Gemini API key |
| `ollama` | Local only | Ollama installed and running on your computer |

All settings are read from **environment variables** first (locally, from the `.env` file),
then from **Streamlit secrets** (online). Keys are never shown in the interface or in error messages.

| Setting | Default | Meaning |
|---|---|---|
| `AI_PROVIDER` | `gemini` | `gemini` or `ollama` |
| `GEMINI_API_KEY` | – | Your Gemini key (required for `gemini`) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name. Check which models are free in Google AI Studio and change it if needed. |
| `OLLAMA_MODEL` | `llama3.2` | Model installed in Ollama |
| `OLLAMA_HOST` | `http://localhost:11434` | Address of the Ollama server |

---

## Run on Windows (local)

### Before you start
- Install **Python 3.11 or 3.12** from https://www.python.org/downloads/ (tick **"Add Python to PATH"**).
- For Gemini: create a free API key in **Google AI Studio** (https://aistudio.google.com/apikey).

### Step 1 – Open the project folder
```
cd path\to\AskMyPDF
```

### Step 2 – Create and activate a virtual environment
```
python -m venv venv
venv\Scripts\activate
```
> In PowerShell, if scripts are blocked, use Command Prompt or run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Step 3 – Install the dependencies
```
pip install -r requirements.txt
```
This can take several minutes (Sentence Transformers installs PyTorch).

### Step 4 – Configure the AI provider

**Option A – Gemini (recommended)**
```
copy .env.example .env
notepad .env
```
Set your key (keep `AI_PROVIDER=gemini`):
```
AI_PROVIDER=gemini
GEMINI_API_KEY=your-real-key-here
```

**Option B – Ollama with Llama 3.2 (local, no key, no internet needed for answers)**
1. Install Ollama from https://ollama.com/download
2. Download the model once:
   ```
   ollama pull llama3.2
   ```
3. In your `.env` file set:
   ```
   AI_PROVIDER=ollama
   OLLAMA_MODEL=llama3.2
   ```
4. Make sure Ollama is running (the Ollama app in the system tray, or `ollama serve`).

> Llama 3.2 is a small model, so answers are usually less accurate and slower than Gemini,
> and it may sometimes ignore the page-reference format (the app then shows all retrieved pages).

### Step 5 – Run the app
```
streamlit run app.py
```
Your browser opens at http://localhost:8501.
The first run downloads the embedding model (~90 MB) once.

---

## Deploy for free on Streamlit Community Cloud

> Online, use `AI_PROVIDER=gemini`. Ollama only works on your own computer.

### 1. Prepare the GitHub repository
1. Create a free account on https://github.com and a new repository (public or private).
2. Upload the project files. **Do not upload** `.env` or `.streamlit/secrets.toml`
   (both are already listed in `.gitignore`). Only `.env.example` and `secrets.toml.example` should be in the repository.
3. Make sure `app.py` and `requirements.txt` are in the repository.

> If you ever commit a real key by mistake, delete that key in Google AI Studio and create a new one.
> Removing it from the file later is not enough, because it stays in the git history.

### 2. Get a Gemini API key
Create a key in Google AI Studio (https://aistudio.google.com/apikey).

### 3. Create the app
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Choose to create a new app, then select your repository and branch.
3. Set **Main file path** to `app.py`.
4. Open **Advanced settings**:
   - **Python version:** choose **3.12** (or 3.11) for the best package compatibility.
   - **Secrets:** paste the following (use your real key):
     ```toml
     AI_PROVIDER = "gemini"
     GEMINI_API_KEY = "your-real-key-here"
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     ```
5. Click **Deploy**.

The first start is slow: Streamlit installs the packages (including PyTorch), and the app
downloads the embedding model the first time someone uploads a PDF.

### 4. Changing secrets later
Open your app's **Settings → Secrets** in your Streamlit workspace, edit the values and save.
If the change does not apply, reboot the app from the app menu.

### Memory and performance on the free tier
Streamlit's documentation lists limits of roughly 2.7 GB RAM and 2 CPU cores per app (these numbers can change).
AskMyPDF is designed to stay well inside them:
- The embedding model is loaded **once** with `@st.cache_resource` and shared by all users.
- It runs on **CPU** with small batches (`batch_size=16`).
- Only the text chunks and vectors are kept in memory – the PDF file itself is not stored.
- PDFs are limited to **200 pages** and uploads to **20 MB**.
- Memory is released when you press **Upload new PDF**.
- Apps with no traffic go to **sleep** after a while; the first visitor wakes the app (a short wait).

### Free-tier privacy note
Data sent to Google's free (unpaid) Gemini quota may be used by Google to improve its products, and human reviewers may read it.
Do not upload confidential or personal documents to the deployed app. Always check Google's current Gemini API terms.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| "Gemini API key not found" | Locally: check `.env` and restart. Online: add `GEMINI_API_KEY` in the app's Secrets settings. |
| "The Gemini API key is not valid" | Create a new key in Google AI Studio and update `.env` or the secrets. |
| "The free Gemini quota has been reached" | You hit the free per-minute or daily limit. Wait a minute, or try again later. |
| "Gemini is temporarily unavailable" | Google's service is busy. Try again shortly (the app already retries once). |
| "The Gemini model ... was not found" | Set `GEMINI_MODEL` to a model that is available to you in Google AI Studio. |
| "Could not connect to Ollama" | Start Ollama, check `OLLAMA_HOST`, and remember it works only locally. |
| "The Ollama model ... is not installed" | Run `ollama pull llama3.2`. |
| "No readable text was found" | The PDF is scanned (images only). This project has no OCR. |
| App crashes or restarts online | It may have hit memory limits. Use a smaller PDF, and reboot the app. |
| `streamlit` is not recognized (Windows) | Activate the virtual environment: `venv\Scripts\activate`. |

> Optional, if the online build is very slow: Linux installs of PyTorch can be large because they include GPU libraries.
> A CPU-only PyTorch build is smaller, but whether Community Cloud accepts the extra package index is not guaranteed,
> so try it only if the default build fails.

---

## Architecture

```
┌────────────┐   ┌──────────────┐   ┌───────────────────┐   ┌──────────────────┐
│  Streamlit │──▶│ pdf_reader   │──▶│  text_processor   │──▶│   embeddings     │
│  (app.py)  │   │ text + page  │   │ chunks + page no. │   │ vectors + FAISS  │
└─────┬──────┘   └──────────────┘   └───────────────────┘   └────────┬─────────┘
      │                                                              │ kept in
      │ question                                                     ▼ session state
      │                                                     ┌──────────────────┐
      └────────────────────────────────────────────────────▶│  search_index()  │
                                                            │  top 4 chunks    │
      ┌──────────────────────────────────────────────┐      └────────┬─────────┘
      │ chatbot.py: chunks + question ──▶ Gemini or  │◀──────────────┘
      │ Ollama (AI_PROVIDER) → answer + page numbers │
      └──────────────────┬───────────────────────────┘
                         ▼
               Answer + page references shown in the chat
```

| File | Responsibility |
|---|---|
| `app.py` | Screens, buttons, session state, calls the other modules in order |
| `pdf_reader.py` | Opens the PDF and returns `[{"page": 1, "text": "..."}]` (with a page limit) |
| `text_processor.py` | Cleans text and returns `[{"text": "...", "page": 1}]` chunks |
| `embeddings.py` | Loads the cached CPU model, builds the FAISS index, searches it |
| `chatbot.py` | Reads settings, builds the prompt, calls Gemini or Ollama, handles errors, returns answer + pages |

## RAG Workflow

**A. When a PDF is uploaded (done once per PDF)**
1. **Extract** – PyMuPDF reads the text of each page.
2. **Chunk** – each page is split into pieces of about 1000 characters (200 overlap); every chunk keeps its page number.
3. **Embed** – Sentence Transformers converts each chunk into a vector of 384 numbers that represents its meaning.
4. **Index** – the vectors are stored in a FAISS index kept in `st.session_state`, so the same PDF is never processed twice.

**B. When the user asks a question (done every time)**
1. **Embed the question** with the same model.
2. **Retrieve** – FAISS returns the 4 chunks with the highest cosine similarity.
3. **Augment** – the chunks (labelled with page numbers), recent chat history and the question go into a prompt with strict rules: *answer only from the context; otherwise say it is not found*.
4. **Generate** – Gemini (or Ollama) writes the answer and lists the pages it used.
5. **Display** – the answer appears with page reference tags. If the answer is "not found", no pages are shown.

## Design Decisions (useful for explaining the project)

- **Provider chosen by configuration** – `AI_PROVIDER` selects Gemini or Ollama; the rest of the app does not change.
- **Secrets stay out of the code** – keys come from `.env` (local) or Streamlit secrets (online), and are redacted from error messages.
- **Page-by-page chunking** – a chunk never mixes two pages, so page references are always correct.
- **Local embeddings** – searching costs nothing, and only the 4 relevant excerpts are sent to the AI model.
- **Graceful errors** – quota (429), unavailable service (5xx), invalid key, missing model and network problems each show a clear message; a busy server is retried once.
- **`@st.cache_resource`** – the embedding model loads once, not on every rerun.
- **MD5 hash of the file** – detects if the same PDF is uploaded again, avoiding reprocessing.

## Limitations

- Scanned/image-only PDFs are not supported (no OCR).
- Tables and multi-column layouts may be extracted in a slightly mixed order.
- Follow-up questions such as "tell me more" are searched using only the new question, so retrieval may be weaker.
- Data is kept in memory only; closing the tab or restarting the app clears everything.
- The free Gemini tier has rate limits and daily limits, and answer quality depends on the model.
