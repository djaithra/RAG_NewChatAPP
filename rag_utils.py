from http import client
import os
from pathlib import Path
import chromadb
import streamlit as st
from typing import List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_env():
    print("🔹 Loading environment variables...")
    load_dotenv(".env", override=True)
    return {
        # Google API variables
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY"),
        "GOOGLE_CHAT_MODEL_NAME": os.getenv("GOOGLE_CHAT_MODEL_NAME"),
        "GOOGLE_EMBED_MODEL_NAME": os.getenv("GOOGLE_EMBED_MODEL_NAME"),
        "GOOGLE_API_BASE_URL": os.getenv("GOOGLE_API_BASE_URL"),
        "GOOGLE_PROJECT": os.getenv("GOOGLE_PROJECT"),
        "GOOGLE_LOCATION": os.getenv("GOOGLE_LOCATION"),
    }


def load_documents_from_path(path: str, source_name: str | None = None) -> List[Document]:
    p = Path(path)
    display_source = source_name or p.name

    def _decorate_documents(docs: List[Document]) -> List[Document]:
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["display_source"] = display_source
        return docs

    if p.suffix.lower() == ".pdf" and PyPDFLoader is not None:
        loader = PyPDFLoader(str(p))
        return _decorate_documents(loader.load())
    elif p.suffix.lower() == ".txt" and TextLoader is not None:
        loader = TextLoader(str(p), encoding="utf8")
        return _decorate_documents(loader.load())
    elif p.suffix.lower() == ".docx":
        try:
            import docx2txt

            text = docx2txt.process(str(p))
            return [
                Document(
                    page_content=text,
                    metadata={"source": str(p), "display_source": display_source},
                )
            ]
        except Exception:
            return []
    else:
        return []


def _format_source_label(doc: Document, fallback_index: int) -> str:
    md = doc.metadata or {}
    source = md.get("display_source") or md.get("source") or f"doc-{fallback_index}"
    source_name = Path(str(source)).name

    if md.get("page") is not None:
        try:
            return f"{source_name} | page {int(md['page']) + 1}"
        except Exception:
            return f"{source_name} | page {md['page']}"

    if md.get("chunk") is not None:
        return f"{source_name} | chunk {md['chunk']}"

    return source_name


def _build_cited_context(retrieved_docs: List[Document]) -> str:
    parts: List[str] = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        source_label = _format_source_label(doc, idx)
        parts.append(f"[source: {source_label}]\n{doc.page_content}")
    return "\n\n".join(parts)


def load_and_chunk_document(docs: List[Document]) -> List[Document]:
    print("\n🔹 Loading and chunking document...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    documents = [
        Document(page_content=chunk.page_content, metadata=chunk.metadata)
        for chunk in chunks
    ]
    print(f"✅ Created {len(documents)} chunks: {chunks}")
    return documents


def create_vector_store(
    documents: List[Document],
    env: dict,
    *,
    persist_directory: str = "./vector_data_store/chroma_db",
    collection_name: str = "default_collection",
    allow_duplicates: bool = False,
) -> Chroma:
    print("\n🔹 Creating embeddings and persistent ChromaDB vector store...")

    # Create persist directory if it doesn't exist
    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    # Initialize embeddings
    try:
        embed_kwargs: dict = {
            "model": env["GOOGLE_EMBED_MODEL_NAME"],
            "api_key": env["GOOGLE_API_KEY"],
        }
        if env.get("GOOGLE_API_BASE_URL"):
            embed_kwargs["base_url"] = env["GOOGLE_API_BASE_URL"]
        if env.get("GOOGLE_PROJECT"):
            embed_kwargs["project"] = env["GOOGLE_PROJECT"]
        if env.get("GOOGLE_LOCATION"):
            embed_kwargs["location"] = env["GOOGLE_LOCATION"]
        embedding = GoogleGenerativeAIEmbeddings(**embed_kwargs)
    except KeyError as ke:
        raise KeyError(
            f"Missing required env key: {ke}. Required: GOOGLE_EMBED_MODEL_NAME, GOOGLE_API_KEY"
        ) from ke
    except Exception as e:
        print(f"❌ Error initializing embeddings: {e}")
        raise

    # Create ChromaDB persistent vector store
    try:
        db = Chroma.from_documents(
            documents=documents or [],
            embedding=embedding,
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        print(
            f"✅ Persistent ChromaDB vector store ready at '{persist_directory}'. "
            f"Inserted {len(documents)} documents into collection '{collection_name}'."
        )
        return db
    except Exception as e:
        print(f"❌ Error creating ChromaDB store: {e}")
        raise


def initialize_llm(env):
    print("\n🔹 Initializing LLM...")
    llm_kwargs: dict = {
        "model": env["GOOGLE_CHAT_MODEL_NAME"],
        "api_key": env["GOOGLE_API_KEY"],
        "temperature": 0.0,
    }
    if env.get("GOOGLE_API_BASE_URL"):
        llm_kwargs["client_options"] = env["GOOGLE_API_BASE_URL"]
    if env.get("GOOGLE_PROJECT"):
        llm_kwargs["project"] = env["GOOGLE_PROJECT"]
    if env.get("GOOGLE_LOCATION"):
        llm_kwargs["location"] = env["GOOGLE_LOCATION"]

    llm = ChatGoogleGenerativeAI(**llm_kwargs)
    print("✅ LLM initialized successfully.")
    return llm


def build_pipeline(vector_store, llm):
    print("\n🔹 Building retrieval pipeline...")
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a helpful assistant. Use the retrieved context to answer.\n"
                        "The context includes source tags like [source: <file | section>].\n"
                        "Cite those exact source tags after each factual statement.\n"
                    "If the context is insufficient, say: "
                    "'I cannot answer this question based on the provided context.'"
                ),
            ),
            # Inject prior turns:
            ("system", "Conversation so far:\n{history}"),
            # Latest user turn with context
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    # Build context via retriever
    build_context = RunnableParallel(
        {
            "context": lambda x: _build_cited_context(retriever.invoke(x["question"])),
            "history": lambda x: x.get("history", ""),
            "question": lambda x: x["question"],
        }
    )
    chain = build_context | prompt | llm
    print("✅ Pipeline ready.")
    return chain


@st.cache_resource  # survives reruns in the same process
def get_vector_store(
    env: dict,
    persist_directory: str = "./vector_data_store/chroma_db",
    collection_name: str = "default_collection",
):
    # build the same embedding object that was used when the store was created
    embed_kwargs: dict = {
        "model": env["GOOGLE_EMBED_MODEL_NAME"],
        "api_key": env["GOOGLE_API_KEY"],
    }
    if env.get("GOOGLE_API_BASE_URL"):
        embed_kwargs["base_url"] = env["GOOGLE_API_BASE_URL"]
    if env.get("GOOGLE_PROJECT"):
        embed_kwargs["project"] = env["GOOGLE_PROJECT"]
    if env.get("GOOGLE_LOCATION"):
        embed_kwargs["location"] = env["GOOGLE_LOCATION"]

    embedding = GoogleGenerativeAIEmbeddings(**embed_kwargs)

    # instantiate the Chroma store; if the directory/collection already exists it will be loaded,
    # otherwise an empty store is created and persisted when documents are added.
    db = Chroma(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=persist_directory,
    )

    return db


def is_vector_store_exists(
    persist_directory: str = "./vector_data_store/chroma_db", collection_name: str = "default_collection"
) -> bool:
    is_vector_store_exists = False
    # check for the presence of the persisted ChromaDB directory
    chroma_path = Path(persist_directory)
    if chroma_path.exists() and chroma_path.is_dir():
        client = chromadb.PersistentClient(path=persist_directory)
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            is_vector_store_exists = True
    else:
        print("ChromaDB store directory does NOT exist")

    return is_vector_store_exists

def get_chroma_collections(persist_directory: str = "./vector_data_store/chroma_db") -> list:
    """Return all collection names present in the persistent ChromaDB store."""
    chroma_path = Path(persist_directory)
    if not (chroma_path.exists() and chroma_path.is_dir()):
        return []
    try:
        chroma_client = chromadb.PersistentClient(path=str(chroma_path))
        return sorted([c.name for c in chroma_client.list_collections()])
    except Exception:
        return []