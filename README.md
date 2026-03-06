# awesome-langgraph

Hands-on LangGraph examples covering:

- Basic notebook workflows
- Human-in-the-loop (HITL) decisions
- MCP tool integration (local + hosted)
- Short-term and long-term memory patterns
- Retrieval-Augmented Generation (RAG) with FAISS

## Project layout

```text
.
|-- main.py
|-- langgraph-basic-workflows/
|   |-- bmi-calculator.ipynb
|   |-- document-triage.ipynb
|   `-- student-helper.ipynb
|-- langgraph-with-hitl/
|   `-- with_hitl.py
|-- langgraph-with-mcp/
|   |-- mcp-client.py
|   `-- mcp-server.py
|-- langgraph-with-memory/
|   |-- ltm/
|   |   |-- basics.ipynb
|   |   `-- chatbot_with_memories.ipynb
|   `-- stm/
|       |-- summarization_method.ipynb
|       `-- trimming_method.ipynb
`-- langgraph-with-rag/
	|-- custom_vectorstore.py
	|-- rag.ipynb
	|-- rag_chatbot.py
	`-- faiss_index/
```

## Prerequisites

- Python `3.12+`
- `pip` and virtual environment support
- API keys for the examples you want to run

## Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

If you run into missing imports for dotenv utilities, install:

```bash
pip install python-dotenv
```

3. Create a `.env` file in the repository root (example):

```env
GROQ_API_KEY=your_groq_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
GOOGLE_API_KEY=your_google_ai_key
TAVILY_API_KEY=your_tavily_key
```

## Run examples

### 1) Basic workflows (notebooks)

Open and run notebooks from `langgraph-basic-workflows/`:

- `langgraph-basic-workflows/bmi-calculator.ipynb`
- `langgraph-basic-workflows/document-triage.ipynb`
- `langgraph-basic-workflows/student-helper.ipynb`

### 2) Human-in-the-loop stock assistant

```bash
python langgraph-with-hitl/with_hitl.py
```

What it demonstrates:

- Tool calling with LangGraph
- Human approval via `interrupt(...)` before stock purchase
- Threaded state using `MemorySaver`

### 3) MCP integration (local server + client)

Terminal 1:

```bash
python langgraph-with-mcp/mcp-server.py
```

Terminal 2:

```bash
python langgraph-with-mcp/mcp-client.py
```

What it demonstrates:

- Serving tools over MCP using FastMCP
- Consuming MCP tools through `MultiServerMCPClient`
- Combining manual and MCP tools in one agent

### 4) Memory patterns (notebooks)

Explore notebooks in `langgraph-with-memory/`:

- `langgraph-with-memory/stm/trimming_method.ipynb`
- `langgraph-with-memory/stm/summarization_method.ipynb`
- `langgraph-with-memory/ltm/basics.ipynb`
- `langgraph-with-memory/ltm/chatbot_with_memories.ipynb`

### 5) RAG chatbot (FAISS + web search + MCP)

Run from inside `langgraph-with-rag/` so the FAISS index path resolves as expected:

```bash
cd langgraph-with-rag
python rag_chatbot.py
```

What it demonstrates:

- Local FAISS vector store retrieval
- Embeddings with Google Generative AI
- Optional web search tool with HITL confirmation
- Hosted MCP tools (smolurls MCP endpoint)

## Notes

- `main.py` is a minimal starter file and not used by the example workflows.
- The `faiss_index/` folder stores persisted vector index data for RAG examples.
- Type `exit` or `quit` in CLI demos to end the loop.

