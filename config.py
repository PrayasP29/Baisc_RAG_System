import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
print("Embedding Model:", EMBEDDING_MODEL)
print("API Key Loaded:", OPENROUTER_API_KEY[:10] + "...")
print("Embedding Model:", EMBEDDING_MODEL)
print(repr(EMBEDDING_MODEL))