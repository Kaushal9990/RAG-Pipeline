
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "db" / "chroma_db"

COLLECTION_NAME = "company_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:1b"


# --------------------------------------------------
# 2. Load local embedding model
# --------------------------------------------------

print("\nLoading Hugging Face embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# --------------------------------------------------
# 3. Connect to existing ChromaDB
# --------------------------------------------------

print("\nConnecting to ChromaDB...")

if not DB_DIR.exists():
    raise FileNotFoundError(
        f"ChromaDB directory not found: {DB_DIR}. "
        "Run ingestion_pipeline.py first."
    )

vector_store = Chroma(
    persist_directory=str(DB_DIR),
    embedding_function=embedding_model,
    collection_name=COLLECTION_NAME
)

print("Successfully connected to ChromaDB!")


# --------------------------------------------------
# 4. Initialize local Ollama LLM
# --------------------------------------------------

print("\nLoading local Ollama model...")

llm = OllamaLLM(
    model=LLM_MODEL,
    temperature=0
)

print("Ollama model initialized!")


# --------------------------------------------------
# 5. Create prompt template
# --------------------------------------------------

prompt = PromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the user's question using only the
provided context.

If the answer is not available in the context,
clearly say that you don't know based on the
provided documents.

Do not invent information.

Context:
{context}

Question:
{question}

Answer:
""")


# --------------------------------------------------
# 6. Create retriever
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# 7. Retrieval and generation pipeline
# --------------------------------------------------

def retrieve_documents(query):
    """Retrieve the most relevant document chunks."""

    print("\nSearching relevant documents...")

    relevant_docs = retriever.invoke(query)

    return relevant_docs


def generate_answer(query, relevant_docs):
    """Generate an answer using the local LLM."""

    if not relevant_docs:
        return "I don't know based on the provided documents."

    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    final_prompt = prompt.format(
        context=context,
        question=query
    )

    answer = llm.invoke(final_prompt)

    return answer


# --------------------------------------------------
# 8. Main function
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("       LOCAL RAG RETRIEVAL PIPELINE")
    print("=" * 60)

    # Check whether the collection contains documents
    count = vector_store._collection.count()

    print(f"\nTotal stored chunks: {count}")

    if count == 0:
        raise ValueError(
            "The ChromaDB collection is empty. "
            "Run ingestion_pipeline.py first."
        )

    print("\nYou can now ask questions about your documents.")
    print("Type 'exit' to stop.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("\nExiting RAG pipeline. Goodbye!")
            break

        if not query:
            print("Please enter a valid question.")
            continue

        # Step 1: Retrieve relevant documents
        relevant_docs = retrieve_documents(query)

        # Step 2: Display retrieved context
        print("\n" + "=" * 60)
        print("RETRIEVED DOCUMENTS")
        print("=" * 60)

        for i, doc in enumerate(relevant_docs, 1):

            print(f"\nDocument {i}:")
            print(f"Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Content:\n{doc.page_content}")
            print("-" * 50)

        # Step 3: Generate answer
        print("\nGenerating answer using local LLM...")

        answer = generate_answer(query, relevant_docs)

        # Step 4: Display final answer
        print("\n" + "=" * 60)
        print("GENERATED ANSWER")
        print("=" * 60)

        print(answer)

        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
