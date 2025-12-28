import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

load_dotenv()

class LawFirmRAG:
    def __init__(self):
        """Initialize the RAG system for law firms"""
        self.api_key = os.getenv("Groq_API_KEY")

        # Initialize Groq LLM (fast and free!)
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=self.api_key,
            temperature=0.2
        )

        # Use FREE local embeddings (no API limits!)
        print("[*] Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("[+] Embedding model ready")

        self.vectorstore = None
        self.qa_chain = None

    def load_documents(self, pdf_folder_path):
        """Load all PDF documents from folder"""
        print("[*] Loading legal documents...")

        loader = DirectoryLoader(
            pdf_folder_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )

        documents = loader.load()
        print(f"[+] Loaded {len(documents)} pages from PDF files")
        return documents

    def split_documents(self, documents):
        """Split documents into smaller chunks for better retrieval"""
        print("[*] Splitting documents into chunks...")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        texts = text_splitter.split_documents(documents)
        print(f"[+] Created {len(texts)} searchable chunks")
        return texts

    def create_vectorstore(self, texts):
        """Create vector database from document chunks"""
        print("[*] Creating vector database...")

        self.vectorstore = FAISS.from_documents(
            documents=texts,
            embedding=self.embeddings
        )

        self.vectorstore.save_local("./faiss_db")
        print("[+] Vector database created and saved")

    def setup_qa_chain(self):
        """Setup the question-answering chain"""

        prompt_template = """You are a legal assistant helping lawyers find information in case files and legal documents.

Use the following context from legal documents to answer the question accurately.

Important guidelines:
- Only answer based on the provided context
- If you're not sure or don't have enough information, say so
- Cite the source document when possible
- Use clear, professional language
- If the question is in Urdu, respond in Urdu

Context from documents:
{context}

Question: {question}

Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )

        print("[+] QA system ready!")

    def ask_question(self, question):
        """Ask a question and get answer with sources"""
        if not self.qa_chain:
            return {
                "answer": "Please load documents first!",
                "sources": []
            }

        result = self.qa_chain({"query": question})

        return {
            "answer": result["result"],
            "sources": result["source_documents"]
        }

    def process_documents(self, pdf_folder_path):
        """Complete pipeline: load -> split -> vectorize -> setup QA"""
        print("\n[*] Starting document processing pipeline...\n")

        # Step 1: Load
        documents = self.load_documents(pdf_folder_path)
        if not documents:
            print("[!] No documents found!")
            return False

        # Step 2: Split
        texts = self.split_documents(documents)

        # Step 3: Create vector database
        self.create_vectorstore(texts)

        # Step 4: Setup QA
        self.setup_qa_chain()

        print("\n[+] System ready!\n")
        return True
