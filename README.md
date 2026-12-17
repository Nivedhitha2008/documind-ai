# DocuMind AI

An AI-powered document chat and summarisation application built using FastAPI and Retrieval-Augmented Generation (RAG). It uses **Gemini Embedding** for document and query embeddings, **ChromaDB** for vector storage, **Gemini** for answer generation, and **SQLite** for conversation history. A single FastAPI server serves the API and responsive browser UI.

## 🔗 Project Links

- **Live Demo:** [Try DocuMind AI](https://documind-ai-ahl0.onrender.com)
- **GitHub Repository:** [View Source Code](https://github.com/Nivedhitha2008/documind-ai)
## Features

- Upload PDF, TXT and Markdown (`.md`) files (20 MB per file by default).
- Extract PDF text page-by-page while retaining source filename and page metadata.
- Split documents into smaller chunks and generate embeddings using Gemini.
- Store document embeddings in ChromaDB.
- Retrieve relevant passages to answer user questions.
- Generate document-grounded answers with numbered source references.
- Display source filenames, page numbers (when available) and similarity scores.
- Provide a fallback response when the documents do not contain sufficient information.
- Summarise pasted text or uploaded documents.
- Support short, medium and detailed summaries.
- Generate paragraph summaries, bullet points and key takeaways.
- Maintain conversations and message history using SQLite.
- Responsive interface with upload progress, loading indicators and error feedback.

## Technologies Used

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python, FastAPI
- **Embeddings:** Gemini Embedding (`gemini-embedding-001`)
- **LLM:** Google Gemini
- **Vector Database:** ChromaDB
- **Database:** SQLite
- **Document Processing:** PyPDF

## Requirements

- Python 3.12 recommended.
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
- Internet connection for Gemini API access and package installation.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/Nivedhitha2008/documind-ai.git
   ```

2. Open the project folder:

   ```bash
   cd documind-ai
   ```

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate it in Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Create a `.env` file using `.env.example` and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=gemini-embedding-001
   ```

7. Start the application:

   ```bash
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```

8. Open the application:

   `http://localhost:8000`

**Important:** Never commit your `.env` file or expose your API key on GitHub.

## Deployment

DocuMind AI can be deployed as a Python web service on [Render](https://render.com/).

Basic deployment configuration:

- **Repository:** `Nivedhitha2008/documind-ai`
- **Branch:** `main`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `python -m uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Instance Type:** Free

Add the following environment variables in the Render dashboard:

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` |

Keep API keys in the hosting provider's environment-variable settings, not in source code.

**Free hosting limitations:** Render Free services can spin down after inactivity and have limited RAM. Their local filesystem is ephemeral, so uploaded documents, ChromaDB indexes and SQLite history may not survive restarts or redeployments. Documents may need to be uploaded again.

## RAG Workflow

1. The user uploads a PDF, TXT or Markdown document.
2. The application extracts the document text.
3. The text is divided into smaller chunks.
4. Gemini generates embeddings for the document chunks.
5. ChromaDB stores the embeddings.
6. When the user asks a question, the question is converted into an embedding.
7. ChromaDB retrieves the most relevant document passages.
8. Gemini generates an answer using the retrieved context.
9. The application displays the answer with source references.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Application status and model configuration |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/upload` | Upload and process documents |
| POST | `/api/chat` | Ask document-based questions |
| POST | `/api/conversations` | Create a conversation |
| GET | `/api/conversations` | List conversations |
| GET | `/api/conversations/{id}` | Retrieve conversation messages |
| DELETE | `/api/conversations/{id}` | Delete a conversation |
| POST | `/api/summarise` | Summarise supplied text |
| POST | `/api/summarise-document` | Summarise an uploaded document |

FastAPI interactive documentation is available at `/docs`.

## Project Structure

```text
documind-ai/
├── app.py
├── rag/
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
├── data/
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Testing

Run the following commands:

```bash
python -m compileall -q app.py rag tests
python -m unittest discover -s tests -v
```

The tests use controlled components to verify application workflows without requiring live Gemini API calls.

## Limitations

- Scanned or image-only PDFs require OCR, which is not included.
- TXT and Markdown files do not contain page numbers for citations.
- Answer accuracy depends on document quality and retrieval relevance.
- Gemini API usage is subject to model availability, quotas and usage limits.
- Free hosting may have resource and persistent-storage limitations.

## Author

**Nivedhitha K**

B.E. Computer Science and Engineering (AI & ML)

GitHub: [Nivedhitha2008](https://github.com/Nivedhitha2008)

---

**DocuMind AI — Chat with your documents, understand information, and generate summaries.**
