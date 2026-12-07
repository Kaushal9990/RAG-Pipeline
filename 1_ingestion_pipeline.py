
import os
from pathlib import Path

from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DOCS_PATH = BASE_DIR / "docs"
PERSIST_DIRECTORY = BASE_DIR / "db" / "chroma_db"


def load_documents(docs_path=DOCS_PATH):
    """Load all text files from the docs directory."""

    print(f"\nLoading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory {docs_path} does not exist. "
            "Please create it and add your company files."
        )

    loader = DirectoryLoader(
        path=str(docs_path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8",
            "autodetect_encoding": True
        },
        show_progress=True
    )

    documents = loader.load()

    if not documents:
        raise FileNotFoundError(
            f"No .txt files found in {docs_path}."
        )

    print(f"\nSuccessfully loaded {len(documents)} documents.")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i + 1}:")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Content length: {len(doc.page_content)} characters")
        print(f"Content preview: {doc.page_content[:100]}...")
        print(f"Metadata: {doc.metadata}")

    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    """Split documents into smaller chunks."""

    print("\nSplitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated from the documents.")

    print(f"\nSuccessfully created {len(chunks)} chunks.")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i + 1} ---")
        print(f"Source: {chunk.metadata.get('source')}")
        print(f"Length: {len(chunk.page_content)} characters")
        print(f"Content:\n{chunk.page_content}")
        print("-" * 50)

    if len(chunks) > 5:
        print(f"\n...and {len(chunks) - 5} more chunks.")

    return chunks


def create_vector_store(chunks, persist_directory=PERSIST_DIRECTORY):
    """Create embeddings locally and store them in ChromaDB."""

    print("\nInitializing local Hugging Face embeddings...")

    # Free local embedding model (no OpenAI API required)
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("\nCreating ChromaDB vector store...")

    os.makedirs(persist_directory, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(persist_directory),
        collection_name="company_documents",
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("\nSuccessfully created vector store!")
    print(f"Database location: {persist_directory}")
    print(f"Total chunks stored: {len(chunks)}")

    return vectorstore


def main():
    print("=" * 60)
    print("       LOCAL RAG DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    # 1. Load documents
    documents = load_documents()

    # 2. Split documents
    chunks = split_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=100
    )

    # 3. Generate local embeddings and store in ChromaDB
    vectorstore = create_vector_store(chunks)

    print("\n" + "=" * 60)
    print("       INGESTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    return vectorstore


if __name__ == "__main__":
    main()
