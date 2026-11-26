# OpenRouter RAG Chatbot

A full-stack Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangChain**, **OpenRouter**, and **ChromaDB**.

## Features
- **Sidebar API Key Input**: Enter your OpenRouter API key directly in the left sidebar (kept in session state only, never saved to disk), with optional key verification.
- **Document Upload & Processing**: Supports `.pdf`, `.txt`, `.md`, `.docx`, and `.csv` files with automatic extraction, `RecursiveCharacterTextSplitter` chunking, OpenRouter embeddings, and persistent ChromaDB storage (`./chroma_db`).
- **RAG Chatbot**: Streams responses via `langchain-openrouter` (`ChatOpenRouter`), maintains conversation history, and displays retrieved source chunks with page numbers and relevance scores.

## Setup & Run

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (If installing fresh) Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```
