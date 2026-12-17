
import hashlib
import os
import tempfile

import httpx
import ollama
import pymupdf
import streamlit as st

from src.chunker import create_chunks
from src.embeddings import load_embedding_model
from src.llm import DEFAULT_MODEL, get_ollama_client
from src.pdf_loader import load_pdf
from src.prompt import create_prompt
from src.vector_store import (
    add_chunks_to_store,
    create_vector_store,
    search_similar_chunks,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG Assistant")

st.markdown("### Chat with your documents using AI")

st.caption(
    "Upload a PDF, ask questions, and get answers "
    "with relevant page references."
)

st.divider()


# --------------------------------------------------
# LOAD MODELS AND DATABASE
# --------------------------------------------------

@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


@st.cache_resource
def get_collection():
    return create_vector_store(
        collection_name="streamlit_pdf_documents"
    )


# --------------------------------------------------
# CHECK OLLAMA CONNECTION
# --------------------------------------------------

def check_ollama():

    try:
        get_ollama_client().list()
        return True, None

    except (httpx.ConnectError, httpx.TimeoutException):

        host = os.getenv(
            "OLLAMA_HOST",
            "http://127.0.0.1:11434"
        )

        return False, (
            f"Cannot connect to Ollama at {host}. "
            "Start Ollama and try again."
        )

    except ollama.ResponseError as exc:

        return False, f"Ollama API error: {exc}"


ollama_ready, ollama_error = check_ollama()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("System Status")

    if ollama_ready:
        st.success("Ollama Connected")
    else:
        st.error(ollama_error)

    st.divider()

    st.subheader("PDF Information")

    if "pdf_name" in st.session_state:

        st.success("PDF Indexed")

        st.write(
            "File:",
            st.session_state.pdf_name
        )

        st.write(
            "Pages:",
            st.session_state.get("pdf_pages", "N/A")
        )

        st.write(
            "Chunks:",
            st.session_state.get("pdf_chunks", "N/A")
        )

    else:

        st.info("No PDF uploaded yet.")

    st.divider()

    st.caption("Powered by:")
    st.write("• Python")
    st.write("• Streamlit")
    st.write("• ChromaDB")
    st.write("• Sentence Transformers")
    st.write("• Ollama")


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.subheader("📂 Upload Your PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if st.session_state.get("pdf_hash") != file_hash:

        with st.spinner("Reading and indexing PDF..."):

            temp_pdf_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".pdf",
                    delete=False
                ) as temp_pdf:

                    temp_pdf.write(file_bytes)
                    temp_pdf_path = temp_pdf.name

                pages = load_pdf(temp_pdf_path)

                chunks = create_chunks(pages)

                model = get_embedding_model()

                collection = get_collection()

                # Delete old chunks belonging to this PDF.
                collection.delete(
                    where={"source_hash": file_hash}
                )

                # Store new PDF chunks.
                add_chunks_to_store(
                    collection,
                    chunks,
                    model,
                    source_hash=file_hash
                )

                st.session_state.pdf_hash = file_hash
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.pdf_pages = len(pages)
                st.session_state.pdf_chunks = len(chunks)
                st.session_state.messages = []

                st.success("PDF indexed successfully!")

            except (
                OSError,
                ValueError,
                RuntimeError,
                pymupdf.FileDataError
            ) as exc:

                st.error(
                    f"Could not index the PDF: {exc}"
                )

                st.stop()

            finally:

                if temp_pdf_path and os.path.exists(temp_pdf_path):
                    os.unlink(temp_pdf_path)

    st.success(
        f"Ready to chat with: {uploaded_file.name}"
    )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Clear chat button
col1, col2 = st.columns([5, 1])

with col2:

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


st.divider()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# QUESTION AND ANSWER
# --------------------------------------------------

if uploaded_file is not None:

    prompt = st.chat_input(
        "Ask a question about your PDF..."
    )

    if prompt:

        if not ollama_ready:

            st.error(ollama_error)
            st.stop()

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching PDF and generating answer..."
            ):

                try:

                    model = get_embedding_model()

                    collection = get_collection()

                    results = search_similar_chunks(
                        collection,
                        prompt,
                        model
                    )

                    context = ""

                    for i, document in enumerate(
                        results["documents"][0]
                    ):

                        page = results["metadatas"][0][i]["page"]

                        context += (
                            f"\nPage {page}:\n"
                            f"{document}\n"
                        )

                    answer_prompt = create_prompt(
                        context,
                        prompt
                    )

                    response = get_ollama_client().chat(
                        model=DEFAULT_MODEL,
                        messages=[
                            {
                                "role": "user",
                                "content": answer_prompt
                            }
                        ]
                    )

                    answer = response["message"]["content"]

                    unique_pages = sorted(
                        set(
                            metadata["page"]
                            for metadata in results["metadatas"][0]
                        )
                    )

                    if unique_pages:

                        answer += (
                            "\n\n**PDF Sources:** "
                            + ", ".join(
                                str(page)
                                for page in unique_pages
                            )
                        )

                except (
                    httpx.ConnectError,
                    httpx.TimeoutException
                ):

                    answer = (
                        "Could not connect to Ollama. "
                        "Please start the Ollama service."
                    )

                except ollama.ResponseError as exc:

                    answer = f"Ollama API error: {exc}"

            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

else:

    st.info(
        "👆 Upload a PDF above to start asking questions."
    )
