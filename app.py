import streamlit as st
from rag_engine import LawFirmRAG
import os
import tempfile

# Page configuration
st.set_page_config(
    page_title="Legal AI Assistant",
    page_icon="⚖️",
    layout="centered"
)

# Custom CSS for chat-like UI
st.markdown("""
    <style>
    .stApp {
        max-width: 900px;
        margin: 0 auto;
    }
    .upload-box {
        border: 2px dashed #ccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .bot-message {
        background-color: #f5f5f5;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'documents_loaded' not in st.session_state:
    st.session_state.documents_loaded = False
if 'uploaded_files_count' not in st.session_state:
    st.session_state.uploaded_files_count = 0

# Header
st.title("⚖️ Legal AI Assistant")
st.caption("Upload PDFs and ask questions in English or Urdu")

# PDF Upload Section (only show if documents not loaded)
if not st.session_state.documents_loaded:
    st.markdown("---")

    # File uploader
    uploaded_files = st.file_uploader(
        "📄 Upload your PDF documents",
        type=['pdf'],
        accept_multiple_files=True,
        help="Drag and drop or click to upload PDF files"
    )

    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) selected")

        # Process button
        if st.button("🚀 Process Documents", type="primary", use_container_width=True):
            with st.spinner("🔄 Processing your documents..."):
                try:
                    # Create temp directory for uploaded files
                    temp_dir = tempfile.mkdtemp()

                    # Save uploaded files to temp directory
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())

                    # Initialize and process
                    st.session_state.rag_system = LawFirmRAG()
                    success = st.session_state.rag_system.process_documents(temp_dir)

                    if success:
                        st.session_state.documents_loaded = True
                        st.session_state.uploaded_files_count = len(uploaded_files)
                        st.rerun()
                    else:
                        st.error("❌ Failed to process documents")

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    else:
        st.info("👆 Upload PDF files to get started")

# Chat Interface (show after documents are loaded)
else:
    # Show status bar
    col1, col2 = st.columns([3, 1])
    with col1:
        st.success(f"📚 {st.session_state.uploaded_files_count} document(s) loaded")
    with col2:
        if st.button("🔄 New", use_container_width=True):
            st.session_state.documents_loaded = False
            st.session_state.chat_history = []
            st.session_state.rag_system = None
            st.rerun()

    st.markdown("---")

    # Chat history display
    for chat in st.session_state.chat_history:
        # User message
        with st.chat_message("user"):
            st.write(chat["question"])

        # Assistant message
        with st.chat_message("assistant"):
            st.write(chat["answer"])

            # Sources expander
            if chat.get("sources"):
                with st.expander(f"📚 Sources ({len(chat['sources'])})"):
                    for idx, source in enumerate(chat["sources"], 1):
                        content = source.page_content[:300] + "..." if len(source.page_content) > 300 else source.page_content
                        st.text(content)
                        if 'source' in source.metadata:
                            st.caption(f"📄 {os.path.basename(source.metadata['source'])}")
                        st.markdown("---")

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)

        # Get and display response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.rag_system.ask_question(prompt)
                st.write(result["answer"])

                # Sources
                if result["sources"]:
                    with st.expander(f"📚 Sources ({len(result['sources'])})"):
                        for idx, source in enumerate(result["sources"], 1):
                            content = source.page_content[:300] + "..." if len(source.page_content) > 300 else source.page_content
                            st.text(content)
                            if 'source' in source.metadata:
                                st.caption(f"📄 {os.path.basename(source.metadata['source'])}")
                            st.markdown("---")

        # Save to history
        st.session_state.chat_history.append({
            "question": prompt,
            "answer": result["answer"],
            "sources": result["sources"]
        })
