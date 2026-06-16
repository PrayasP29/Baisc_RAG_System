from langchain_chroma import Chroma
from embeddings import OpenRouterEmbeddings
from config import CHROMA_DB_DIR, COLLECTION_NAME
from generation import generate_answer, reformulate_query


def load_vector_store():
    """Load existing Chroma vector store"""

    embedding_model = OpenRouterEmbeddings()

    db = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embedding_model,
        collection_name=COLLECTION_NAME
    )

    return db


def retrieve_documents(query, k=5):
    """Retrieve relevant documents"""

    db = load_vector_store()

    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 20
        }
    )

    relevant_docs = retriever.invoke(query)

    return relevant_docs


def display_results(query, docs):
    """Display retrieved chunks"""

    print("\n" + "=" * 80)
    print(f"USER QUERY: {query}")
    print("=" * 80)

    if not docs:
        print("No relevant documents found.")
        return

    print(f"\nRetrieved {len(docs)} documents\n")

    for i, doc in enumerate(docs, start=1):
        print(f"\nDocument {i}")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
        print("-" * 80)
        print(doc.page_content)
        print("-" * 80)


def main():
    print("\nCompany Knowledge Base Retrieval System")
    print("Type 'exit' to quit\n")

    chat_history = []

    while True:
        query = input("Ask a question: ")

        if query.lower() == "exit":
            print("Goodbye!")
            break

        # Reformulate query using conversation history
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

            # Save turn to history
            chat_history.append({"question": query, "answer": answer})


if __name__ == "__main__":
    main()