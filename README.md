# RAG Milestone AI Workspace

An integrated document-chat and summarisation application built from the three supplied projects. It uses the original RAG implementation as its foundation: **BAAI/bge-small-en-v1.5** for local embeddings, **ChromaDB** for persistent vector storage, **Gemini** for generation, and **SQLite** for conversation history. A single FastAPI server serves both the API and responsive browser UI.

## Features

- Upload PDF, TXT and Markdown (`.md`) files (20 MB per file by default).
- Extract PDF text page-by-page; retain source filename and page metadata.
- Chunk documents using the original RAG chunker and embed with BGE.
- Persist vectors in ChromaDB; retrieve relevant passages for questions.
- Gemini answers with numbered passage references; the UI shows source filename, page (when available) and similarity score.
- Exact unsupported-answer fallback: `I don't have enough information in the provided documents to answer that.`
- Summarise pasted text or load an uploaded document into the summariser; short, medium and detailed lengths; paragraph and bullet formats; key takeaways.
- SQLite conversations, message history, new chats and follow-up context.
- Responsive UI with upload progress, loading/error feedback and navigation.

## Requirements

- Python 3.11 recommended (Python 3.10+ should work with compatible dependency wheels).
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
- Internet access on first launch to install packages and download the BGE model.

## Run locally

1. Unzip the project and open a terminal in `rag-milestone-app`.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your key:

   ```env
   GEMINI_API_KEY=your_real_key
   ```

5. Start the app:

   ```bash
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```

6. Open `http://localhost:8000`.

The BGE model is downloaded by `sentence-transformers` on first use. The first document upload may take longer while the model is downloaded and loaded.

## Run on Replit

1. In Replit, choose **Create Repl → Import from ZIP** (or upload the ZIP into a new Python Repl).
2. Upload `rag-milestone-app.zip`, extract it, and make sure `app.py`, `requirements.txt` and `.replit` are at the Repl project root.
3. Open **Tools → Secrets** (Environment Variables) and add:
   - Key: `GEMINI_API_KEY`
   - Value: your Google AI Studio API key
4. Optionally add `GEMINI_MODEL` with value `gemini-2.5-flash`. The default is already set.
5. Click **Run**. Replit uses `.replit` to start Uvicorn on `0.0.0.0:8000`; open the Replit web preview.

Do not paste your API key into source code or commit a `.env` file. Replit Secrets injects the key into the running process as an environment variable.

## Resource and storage notes

- BGE is a local transformer model. The first use downloads several hundred MB of model files and requires additional RAM to load. Plan for **at least 4 GB RAM**, with more headroom preferable for larger PDFs or multiple uploads. Low-memory/free Replit instances may fail to load PyTorch or the embedding model; this is a resource limitation, not a Gemini API issue.
- ChromaDB persists under `chroma_db/`; uploaded source files are stored under `data/uploads/`; SQLite history is stored in `chat_history.sqlite3`. These are generated at runtime and intentionally excluded from the ZIP.
- Keep the Repl workspace/storage persistent if you need the index and chat history between restarts. Rebuilding the index requires re-uploading source documents if runtime storage was cleared.
- Gemini API usage is subject to Google's model availability, quotas and terms. No paid third-party hosting is required by this application.
- The similarity threshold defaults to `0.30` (`SIMILARITY_THRESHOLD`). Adjust cautiously: too high can reject relevant passages; too low can admit weak matches. Similarity scores are retrieval signals, not proof of factual correctness.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | App status and model configuration |
| GET | `/api/documents` | Indexed filenames and chunk counts |
| POST | `/api/upload` | Multipart document upload and ingestion |
| POST | `/api/chat` | Document-grounded question and answer |
| POST | `/api/conversations` | Create a conversation |
| GET | `/api/conversations` | List conversations |
| GET | `/api/conversations/{id}` | Read conversation messages |
| DELETE | `/api/conversations/{id}` | Delete a conversation |
| POST | `/api/summarise` | Summarise supplied text |
| POST | `/api/summarise-document` | Extract an uploaded document for summarisation |

FastAPI interactive API docs are available at `/docs`.

## Project structure

```text
rag-milestone-app/
├── app.py                  # Unified FastAPI app and API routes
├── rag/                    # Reused RAG modules from supplied project
│   ├── chunker.py
│   ├── config.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── loader.py
│   └── store.py
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── data/                   # Runtime uploads (empty in ZIP)
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── .replit
```

## Testing and known limitations

Run the included checks with:

```bash
python -m compileall -q app.py rag tests
python -m unittest discover -s tests -v
```

The included unit/integration checks use controlled fake embedding, vector-store and Gemini boundaries so the API workflow can be exercised without downloading a transformer or consuming Gemini quota. They do **not** prove live BGE model inference, real Chroma persistence, Gemini network access, or Replit memory availability. Those require installing the listed dependencies, allowing the model download, setting a valid Gemini key and running in the target environment.

Additional limitations:
- PDF citations include page numbers when text extraction is possible. Scanned/image-only PDFs need OCR, which is not bundled.
- TXT and Markdown files do not have page numbers, so citations show the filename only.
- The answer fallback uses a configurable vector-similarity threshold plus a strict grounded-answer instruction. Retrieval thresholds cannot guarantee perfect detection of every unsupported question.
- This starter is intended for a single-user/private Repl. It does not include user authentication, per-user document isolation, virus scanning, or production multi-tenant access controls.
