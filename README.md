# 📚 RAG Document Chatbot

A document question-answering chatbot built using Retrieval-Augmented Generation (RAG).

Users can upload PDF, TXT, or Markdown files and ask questions about their content. The application searches relevant document chunks before generating an answer.

## 🚀 Features

- Upload PDF, TXT, and Markdown files
- Extract text from uploaded documents
- Split documents into smaller chunks
- Generate embeddings using Hugging Face
- Store and search document vectors
- Retrieve relevant document chunks
- Generate answers using Groq LLM
- Streamlit-based chat interface
- Supports multiple uploaded files

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- DeepAgents
- Groq
- Hugging Face Sentence Transformers
- PyPDF
- InMemoryVectorStore

## 🔄 How It Works

```text
Upload Documents
       ↓
Extract Text
       ↓
Split Text into Chunks
       ↓
Create Embeddings
       ↓
Store in Vector Store
       ↓
Search Relevant Chunks
       ↓
Generate Answer with Groq
