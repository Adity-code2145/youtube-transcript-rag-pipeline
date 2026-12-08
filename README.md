# YouTube Transcript RAG Pipeline

A small retrieval-augmented generation (RAG) example that fetches a YouTube
transcript, indexes it locally with FAISS, and answers a question using Groq.

## How it works

1. Fetches the video's English transcript.
2. Splits it into overlapping text chunks.
3. Creates embeddings locally with `sentence-transformers/all-MiniLM-L6-v2`.
4. Stores the embeddings in an in-memory FAISS index and retrieves relevant chunks.
5. Sends the question and retrieved context to Groq's `openai/gpt-oss-20b` chat model.

The embedding model is downloaded on first run into the project's `models/`
directory. Embeddings run locally; a Groq API key is used only for answer
generation.

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access to fetch the transcript, download the embedding model, and call Groq

## Setup (Windows PowerShell)

Clone or place the project on the drive where you want its environment and model
files stored. For example, from `D:\yt-chatbot`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your key to `.env`:

```text
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private; it is excluded by `.gitignore`. Never commit or share your
actual API key.

## Run

```powershell
.\.venv\Scripts\python.exe .\yt_chatBot.py
```

Edit `video_id` and `question` in `yt_chatBot.py` to use another video and
question. The video must have English captions available. Each run makes one
Groq chat request; that request uses your Groq account's quota.
