import requests
from config import OPENROUTER_API_KEY

LLM_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"


def call_llm(messages):
    """Generic call to the LLM with a list of chat messages"""

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": LLM_MODEL,
            "messages": messages
        }
    )

    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def reformulate_query(query, chat_history):
    """
    Rewrite a follow-up question into a standalone question
    using the chat history, so retrieval works correctly.
    """

    if not chat_history:
        return query

    history_text = "\n".join(
        f"User: {turn['question']}\nAssistant: {turn['answer']}"
        for turn in chat_history
    )

    prompt = f"""Given the conversation history and a follow-up question, rewrite the follow-up question to be a standalone question that includes all necessary context. If the follow-up question is already standalone, return it unchanged. Only output the rewritten question, nothing else.

Conversation history:
{history_text}

Follow-up question: {query}

Standalone question:"""

    messages = [{"role": "user", "content": prompt}]
    standalone_query = call_llm(messages)

    return standalone_query.strip()


def generate_answer(query, context_chunks, chat_history=None):
    """Generate an answer using the LLM, grounded in retrieved chunks and aware of chat history"""

    chat_history = chat_history or []

    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in context_chunks
    )

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that answers questions based only on the provided context. If the answer isn't in the context, say you don't know."
        }
    ]

    # Add prior conversation turns for context
    for turn in chat_history:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})

    # Add current question with retrieved context
    user_prompt = f"""Context:
{context}

Question: {query}"""

    messages.append({"role": "user", "content": user_prompt})

    return call_llm(messages)