import os
import sys
from dotenv import load_dotenv

load_dotenv()


def validate_api_key():
    """Check that the API key exists and works before doing anything else"""

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        print("\nERROR: OPENROUTER_API_KEY not found.")
        print("Create a .env file in this folder with:")
        print('OPENROUTER_API_KEY="your-key-here"\n')
        sys.exit(1)

    print(f"API Key Loaded: {api_key[:10]}...")

    # Quick test call to confirm the key actually works
    try:
        import requests

        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 5
            },
            timeout=15
        )

        if response.status_code == 401:
            print("\nERROR: Invalid API key. Check your OPENROUTER_API_KEY in .env\n")
            sys.exit(1)
        elif response.status_code != 200:
            print(f"\nWARNING: API test returned status {response.status_code}.")
            print("Continuing anyway, but requests may fail.\n")
        else:
            print("API key validated successfully.\n")

    except requests.exceptions.RequestException as e:
        print(f"\nWARNING: Could not reach OpenRouter to validate key ({e}).")
        print("Continuing anyway — check your internet connection if errors follow.\n")


def check_vector_store():
    """Make sure the vector store has been ingested before allowing chat"""

    from config import CHROMA_DB_DIR, COLLECTION_NAME
    import chromadb

    if not os.path.exists(CHROMA_DB_DIR):
        print(f"ERROR: Vector store not found at '{CHROMA_DB_DIR}'.")
        print("Run ingestion first:")
        print("    python ingestion_pipeline.py\n")
        sys.exit(1)

    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection_names = [c.name for c in client.list_collections()]

    if COLLECTION_NAME not in collection_names:
        print(f"ERROR: Collection '{COLLECTION_NAME}' not found in vector store.")
        print(f"Available collections: {collection_names}")
        print("Run ingestion first:")
        print("    python ingestion_pipeline.py\n")
        sys.exit(1)

    collection = client.get_collection(COLLECTION_NAME)
    count = collection.count()

    if count == 0:
        print(f"ERROR: Collection '{COLLECTION_NAME}' is empty.")
        print("Run ingestion first:")
        print("    python ingestion_pipeline.py\n")
        sys.exit(1)

    print(f"Vector store ready: '{COLLECTION_NAME}' has {count} documents.\n")


def chat_loop():
    """History-aware CLI chat loop"""

    from retreival_pipeline import retrieve_documents, display_results
    from generation import generate_answer, reformulate_query

    print("=" * 80)
    print("Company Knowledge Base Retrieval System")
    print("Type 'exit' to quit")
    print("=" * 80 + "\n")

    chat_history = []

    while True:
        query = input("Ask a question: ")

        if query.strip().lower() == "exit":
            print("Goodbye!")
            break

        if not query.strip():
            continue

        standalone_query = reformulate_query(query, chat_history)

        if standalone_query != query:
            print(f"(Reformulated: {standalone_query})")

        relevant_docs = retrieve_documents(standalone_query)

        display_results(standalone_query, relevant_docs)

        if relevant_docs:
            print("\nGenerating answer...\n")
            answer = generate_answer(standalone_query, relevant_docs, chat_history)
            print("ANSWER:")
            print(answer)
            print("=" * 80)

            chat_history.append({"question": query, "answer": answer})


def main():
    print("\nStarting RAG Knowledge Base System...\n")
    validate_api_key()
    check_vector_store()
    chat_loop()


if __name__ == "__main__":
    main()