# Law Firm RAG System

AI-powered legal document search assistant. Upload PDFs and ask questions in English or Urdu.

## Features

- Upload multiple PDF documents
- Ask questions in natural language
- Supports English and Urdu
- Shows source citations
- Fast responses using Groq LLM

## Setup

1. Clone the repository:
```bash
git clone https://github.com/KhattakDataLab/law-firm-rag-system.git
cd law-firm-rag-system
```

2. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install streamlit langchain-groq langchain-community langchain-classic langchain-text-splitters faiss-cpu sentence-transformers pypdf python-dotenv tqdm
```

4. Create `.env` file with your API key:
```
Groq_API_KEY=your_groq_api_key_here
```

Get free Groq API key from: https://console.groq.com

5. Run the app:
```bash
streamlit run app.py
```

## Usage

1. Open http://localhost:8501 in your browser
2. Upload PDF documents
3. Click "Process Documents"
4. Ask questions about your documents

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: Groq (Llama 3.1)
- **Embeddings**: HuggingFace (all-MiniLM-L6-v2)
- **Vector Store**: FAISS
- **Framework**: LangChain
