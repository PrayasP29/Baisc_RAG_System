import requests
from langchain_core.embeddings import Embeddings

from config import OPENROUTER_API_KEY, EMBEDDING_MODEL


class OpenRouterEmbeddings(Embeddings):

    def embed_documents(self, texts):
        embeddings = []

        for text in texts:
            response = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": EMBEDDING_MODEL,
                    "input": [text]
                }
            )

            #print("Status:", response.status_code)
            #print("Response:", response.text)

            response.raise_for_status()

            embedding = response.json()["data"][0]["embedding"]
            embeddings.append(embedding)

        return embeddings

    def embed_query(self, text):
        response = requests.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": EMBEDDING_MODEL,
                "input": [text]
            }
        )

        #print("Status:", response.status_code)
        #print("Response:", response.text)

        response.raise_for_status()

        return response.json()["data"][0]["embedding"]