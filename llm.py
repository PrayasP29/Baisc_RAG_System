import os
import requests
from config import OPENROUTER_API_KEY

LLM_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

def generate_answer(query, context_chunks):
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in context_chunks
    )

    prompt = f"""Answer the question based only on the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {query}

Answer:"""

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}]
        }
    )

    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]