import os 
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embeddings import OpenRouterEmbeddings
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
from langchain_chroma import Chroma
from config import (
    OPENROUTER_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DB_DIR,
    COLLECTION_NAME
)

def load_documents(docs_path="docs"):
    """Load all text files from the docs directory"""
    
    print(f"Loading documents from {docs_path}...")

    # Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory {docs_path} does not exist. Please create it and add your company files."
        )

    # Load all .txt files from the docs directory
    loader = DirectoryLoader(
        path=docs_path,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={
        "encoding": "utf-8",
        "autodetect_encoding": True}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(
            f"No .txt files found in {docs_path}. Please add your company documents."
        )

    # Show first 2 documents
    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  Metadata: {doc.metadata}")

    return documents

if __name__ == "__main__":
    documents = load_documents()
    print(f"\nSuccessfully loaded {len(documents)} documents.")



def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into smaller chunks using RecursiveCharacterTextSplitter"""

    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = text_splitter.split_documents(documents)

    print(f"\nCreated {len(chunks)} chunks")

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print("Content Preview:")
            print(chunk.page_content[:200] + "...")
            print("-" * 50)

        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks



def create_vector_store(
    chunks,
    persist_directory="./chroma_db"
):
    """Create and persist ChromaDB vector store"""

    print("Creating embeddings and storing in ChromaDB...")

    embedding_model = OpenRouterEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_name="company_knowledge_base",
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    print(f"Vector store created successfully!")
    print(f"Stored {len(chunks)} chunks")
    print(f"Saved to {persist_directory}")

    return vectorstore

def main():
    print("Main function")

    documents=load_documents(docs_path="docs")
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)

    print("\nRAG ingestion completed successfully!")

if __name__ == "__main__":
    main()

