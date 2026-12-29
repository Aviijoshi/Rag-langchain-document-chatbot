"""Streamlit interface for asking questions about uploaded documents."""

from __future__ import annotations

import hashlib
import io
import uuid

import streamlit as st
from dotenv import load_dotenv
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from prompts import (
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)

load_dotenv()


def uploaded_file_to_document(uploaded_file) -> Document:
    """Read an uploaded PDF, TXT, or Markdown file."""

    raw_data = uploaded_file.getvalue()
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(raw_data))
        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )
    else:
        text = raw_data.decode("utf-8", errors="replace")

    if not text.strip():
        raise ValueError(
            f"No readable text was found in {uploaded_file.name}."
        )

    return Document(
        page_content=text,
        metadata={"source": uploaded_file.name},
    )


def file_set_id(uploaded_files) -> str:
    """Create a unique ID for uploaded files."""

    digest = hashlib.sha256()

    for uploaded_file in uploaded_files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())

    return digest.hexdigest()


def build_agent(documents: list[Document]):
    """Create embeddings, vector store, search tool, and agent."""

    # Hugging Face embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector store
    vector_store = InMemoryVectorStore(embeddings)

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(documents)

    # Store chunks in vector database
    vector_store.add_documents(chunks)

    # Agent filesystem backend
    backend = StateBackend()

    @tool(parse_docstring=True)
    def search_documentation(query: str) -> str:
        """Search uploaded documents and save matching chunks.

        Args:
            query: Natural-language search query.

        Returns:
            File paths where retrieved chunks were saved.
        """

        retrieved_docs = vector_store.similarity_search(
            query,
            k=min(4, len(chunks)),
        )

        batch_id = uuid.uuid4().hex[:8]

        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"

            content = (
                f"# Source: "
                f"{doc.metadata.get('source', 'unknown')}\n\n"
                f"{doc.page_content}"
            )

            uploads.append(
                (path, content.encode("utf-8"))
            )

            saved_paths.append(path)

        backend.upload_files(uploads)

        return (
            f"Saved {len(saved_paths)} document chunks:\n"
            + "\n".join(saved_paths)
        )

    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
            max_concurrent_analysts=3
        )
    )

    analyst = {
        "name": "chunk-analyst",
        "description": (
            "Analyze one retrieved document chunk "
            "for the user's question."
        ),
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }

    # Groq chat model
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
    )

    agent = create_deep_agent(
        model=model,
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
    )

    return agent, len(chunks)


def final_text(result: dict) -> str:
    """Extract the final text response from agent result."""

    for message in reversed(result.get("messages", [])):
        content = getattr(message, "content", "")

        if isinstance(content, str) and content.strip():
            return content

        text = getattr(message, "text", "")

        if isinstance(text, str) and text.strip():
            return text

    return "The agent did not return a text response."


def main() -> None:
    st.set_page_config(
        page_title="Document Q&A",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 Chat with your Documents")
    st.write(
        "Upload your documents and ask questions from their content."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Knowledge Base")

        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or Markdown files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )

        process_clicked = st.button(
            "Process Documents",
            type="primary",
            disabled=not uploaded_files,
            use_container_width=True,
        )

        if process_clicked:
            try:
                current_file_set = file_set_id(uploaded_files)

                with st.spinner(
                    "Reading, splitting, and indexing documents..."
                ):
                    documents = [
                        uploaded_file_to_document(file)
                        for file in uploaded_files
                    ]

                    agent, chunk_count = build_agent(documents)

                st.session_state.agent = agent
                st.session_state.file_set_id = current_file_set
                st.session_state.messages = []

                st.success(
                    f"Indexed {len(documents)} files "
                    f"into {chunk_count} chunks."
                )

            except Exception as exc:
                st.error(
                    f"Could not process the documents: {exc}"
                )

        if uploaded_files and "file_set_id" in st.session_state:
            current_file_set = file_set_id(uploaded_files)

            if current_file_set != st.session_state.file_set_id:
                st.warning(
                    "Files changed. Process them again before "
                    "asking questions."
                )

        if st.button(
            "Clear Conversation",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.rerun()

    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    question = st.chat_input(
        "Ask a question about your documents",
        disabled="agent" not in st.session_state,
    )

    if question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner(
                "Searching and analyzing your documents..."
            ):
                try:
                    result = st.session_state.agent.invoke(
                        {
                            "messages": [
                                HumanMessage(content=question)
                            ]
                        }
                    )

                    answer = final_text(result)

                except Exception as exc:
                    answer = (
                        f"I could not answer your question: {exc}"
                    )

            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

    if "agent" not in st.session_state:
        st.info(
            "Upload and process at least one document "
            "to begin chatting."
        )


if __name__ == "__main__":
    main()