# RAG Knowledge Base System

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white&labelColor=555555)
![LangChain](https://img.shields.io/badge/LangChain-vector%20store-1C3C3C?style=flat&labelColor=555555)
![Chroma](https://img.shields.io/badge/Chroma-vector%20db-FFA500?style=flat&labelColor=555555)
![OpenRouter](https://img.shields.io/badge/OpenRouter-LLM%20%2B%20Embeddings-6C5CE7?style=flat&labelColor=555555)
![History Aware](https://img.shields.io/badge/RAG-history%20aware-1E90FF?style=flat&labelColor=555555)
![Status](https://img.shields.io/badge/Status-Active%20Development-2563EB?style=flat&labelColor=555555)

A CLI-based Retrieval-Augmented Generation system that lets you ask natural language questions about your own documents. Ingests `.txt` files into a Chroma vector store, retrieves relevant chunks via MMR search, and generates answers using OpenRouter-hosted LLMs — all with history-aware conversational memory for coherent follow-up questions.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion Phase"]
        A["docs/*.txt"] --> B["DirectoryLoader + TextLoader"]
        B --> C["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=200)"]
        C --> D["OpenRouterEmbeddings<br/>(nvidia/llama-nemotron-embed-vl-1b-v2)"]
        D --> E["Chroma Vector Store<br/>(persisted to chroma_db/)"]
    end

    subgraph Query["Query Phase"]
        F["User Question"] --> G{"Chat History<br/>exists?"}
        G -- Yes --> H["Reformulate into<br/>standalone query via LLM"]
        G -- No --> I["Use original query"]
        H --> J["MMR Retriever<br/>(k=5, fetch_k=20)"]
        I --> J
        E --> J
        J --> K["Retrieved chunks<br/>+ source citations"]
        K --> L["LLM generates answer<br/>with context + history"]
        L --> M["Display answer +<br/>store in chat history"]
        M --> F
    end

    Ingestion -.->|"one-time setup"| Query
```

---

## Features

- **History-aware conversations** — Follow-up questions are automatically reformulated into standalone queries using prior chat history, so you can ask natural multi-turn questions without repeating context.
- **MMR retrieval** — Uses Maximal Marginal Relevance search to balance relevance and diversity in retrieved chunks, reducing redundant results.
- **Free OpenRouter models** — Leverages free-tier embedding and LLM models hosted on OpenRouter. No local GPU required.
- **Modular pipeline** — Ingestion, retrieval, and generation are separate modules. Swap out embedding models, LLMs, or vector databases with minimal changes.
- **Source citations** — Retrieved chunks display their source filename, and the LLM receives source-attributed context for grounded answers.
- **Startup validation** — On launch, the system validates your API key (with a live test call) and checks that the vector store exists and is populated, giving clear error messages if either is missing.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.13 |
| Orchestration | LangChain, langchain-chroma |
| Vector Database | Chroma DB (persistent, HNSW with cosine similarity) |
| Embeddings | OpenRouter API (`nvidia/llama-nemotron-embed-vl-1b-v2:free`) via custom `OpenRouterEmbeddings` class |
| LLM | OpenRouter API (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`) |
| Config | python-dotenv |
| HTTP | requests |

---

## Project Structure

```
RAG/
├── main.py                    # Entry point: validates API key & vector store, starts CLI chat loop
├── ingestion_pipeline.py      # Loads .txt docs, chunks, embeds, and persists to Chroma
├── retreival_pipeline.py      # Loads vector store, retrieves chunks via MMR, displays results
├── generation.py              # Reformulates follow-up queries, generates answers via LLM
├── embeddings.py              # Custom OpenRouterEmbeddings class (LangChain Embeddings interface)
├── llm.py                     # Simpler LLM wrapper (superseded by generation.py)
├── config.py                  # Loads CHROMA_DB_DIR, COLLECTION_NAME, API key from .env
├── check.py                   # Debug utility: lists all Chroma collections and their document counts
├── requirements.txt           # Python dependencies
├── .env                       # API key and configuration (gitignored)
├── .gitignore
├── README.md
├── docs/                      # Source documents (.txt files)
│   ├── google.txt
│   ├── microsoft.txt
│   └── tesla.txt
├── chroma_db/                 # Persisted vector store (gitignored)
└── venv/                      # Python virtual environment (gitignored)
```

---

## Setup and Installation

### Prerequisites

- Python 3.9+
- An [OpenRouter](https://openrouter.ai/) account (free tier works)

### Steps

1. **Clone the repository**

   ```powershell
   git clone <repo-url>
   cd RAG
   ```

2. **Create and activate a virtual environment**

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Set up environment variables**

   Create a `.env` file in the project root with:

   ```env
   OPENROUTER_API_KEY="sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   EMBEDDING_MODEL="nvidia/llama-nemotron-embed-vl-1b-v2:free"
   LLM_MODEL="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
   CHROMA_DB_DIR="./chroma_db"
   COLLECTION_NAME="company_knowledge_base"
   ```

   > **Note:** The LLM model in `.env` is for reference. The actual model used at runtime is hardcoded in `generation.py` (`LLM_MODEL`). Update that variable if you want to switch models.

5. **Add your documents**

   Place `.txt` files in the `docs/` folder. Each file becomes one or more chunks in the vector store.

6. **Run ingestion**

   ```powershell
   python ingestion_pipeline.py
   ```

   This loads all `docs/*.txt`, splits them into chunks (1000 characters with 200 overlap), embeds them via OpenRouter, and persists the vector store to `chroma_db/`.

7. **Run the chat interface**

   ```powershell
   python main.py
   ```

---

## Usage

Start the system:

```powershell
python main.py
```

On launch, the system validates your API key and checks the vector store. If everything passes, you enter the chat loop.

### Sample interaction

```
Starting RAG Knowledge Base System...

API Key Loaded: sk-or-v1-b97e...
API key validated successfully.

Vector store ready: 'company_knowledge_base' has 42 documents.

================================================================================
Company Knowledge Base Retrieval System
Type 'exit' to quit
================================================================================

Ask a question: What does Google do?

(Reformulated: What does Google do?)

================================================================================
USER QUERY: What does Google do?
================================================================================

Retrieved 5 documents

...
ANSWER:
Google is a multinational technology company that specializes in internet-related
services and products, including search, cloud computing, software, and online
advertising technologies.
================================================================================

Ask a question: Who founded it?

(Reformulated: Who founded Google?)

================================================================================
USER QUERY: Who founded Google?
================================================================================
...
ANSWER:
Google was founded by Larry Page and Sergey Brin while they were Ph.D. students
at Stanford University.
================================================================================
```

Notice how the follow-up question "Who founded it?" is reformulated into "Who founded Google?" — the system uses prior chat history to resolve the pronoun `it` before retrieval, ensuring the vector store query contains the full context.

---

## Configuration

All configuration is read from `.env` via `config.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key (required) |
| `EMBEDDING_MODEL` | `nvidia/llama-nemotron-embed-vl-1b-v2:free` | Model used for embedding documents and queries |
| `CHROMA_DB_DIR` | `./chroma_db` | Directory where the Chroma vector store is persisted |
| `COLLECTION_NAME` | `company_knowledge_base` | Name of the Chroma collection |

To change the LLM model, edit the `LLM_MODEL` variable at the top of `generation.py` (currently `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`). You can use any model available on [OpenRouter's free models](https://openrouter.ai/models).

---

## Troubleshooting

### "No relevant documents found" after successful ingestion

This usually means the `COLLECTION_NAME` in `.env` does not match the collection created during ingestion. Run the debug script to inspect your vector store:

```powershell
python check.py
```

Expected output:

```
company_knowledge_base -> 42
```

If no collections are shown, the ingestion may not have completed successfully. If a collection exists with a different name, update `COLLECTION_NAME` in your `.env` to match.

### Debug print statements clutter the terminal

The OpenRouter embedding API responses can be verbose. If you see excessive output, check `embeddings.py` for commented-out `print` statements (lines 25–26 and 48–49). Remove or uncomment them as needed.

```python
# print("Status:", response.status_code)
# print("Response:", response.text)
```

### API key validation fails

- Ensure `.env` exists in the project root and contains `OPENROUTER_API_KEY`.
- The key prefix should be `sk-or-v1-`. Keys from other providers will not work.
- Verify your key is active on the [OpenRouter dashboard](https://openrouter.ai/keys).
- If behind a corporate proxy, the validation test may fail with a connection error; the system will print a warning and continue. Actual API calls will also fail unless proxy settings are configured.

---

## Known Limitations and Future Improvements

- **In-memory chat history** — Conversation history is stored in a Python list and resets when the program restarts. A future version could persist history to SQLite or JSON for continuity across sessions.
- **Single-user CLI** — The current interface is a terminal chat loop. There is no web UI, API server, or messaging platform integration (e.g., WhatsApp, Telegram).
- **Free-tier rate limits** — OpenRouter's free-tier models may have rate limits and lower priority queues. For production use, consider upgrading to a paid OpenRouter plan or switching to a self-hosted model.
- **Embedding model hardcoded in ingestion** — The collection name is hardcoded as a string in `ingestion_pipeline.py` (line 114) rather than reading from config. Ensure both files use the same value.
- **No document update mechanism** — Re-running ingestion creates a new collection. There is no incremental update or deduplication for changed documents.

---

## License

MIT
