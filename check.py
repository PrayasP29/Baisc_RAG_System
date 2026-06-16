import chromadb
from config import CHROMA_DB_DIR

client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
for c in client.list_collections():
    col = client.get_collection(c.name)
    print(c.name, "->", col.count())