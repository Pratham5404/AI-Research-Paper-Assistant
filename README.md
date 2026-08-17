# Research Paper Assistant (RAG)

A Retrieval-Augmented Generation app that lets you upload one or more research
papers and actually talk to them - ask questions, get grounded answers with
page-level citations, and pull structured summaries, instead of skimming 20
pages to find one paragraph.

I built this to get hands-on with the full RAG stack end to end: chunking
strategy, embeddings, vector search, and prompt design for grounded (not
hallucinated) answers - rather than just calling an off-the-shelf API.

## Why this exists

Reading through multiple papers to answer a specific question ("did any of
these use the same evaluation dataset?") is slow and easy to get wrong from
memory. This tool retrieves the actual relevant passages first, and only then
asks the LLM to answer - so the answer is grounded in the paper text, and you
can click through to verify exactly where it came from.

## Features

- **Multi-document upload** - drop in several PDFs at once, query across all of them
- **Semantic search** - retrieval by meaning, not keyword matching (a question about "overfitting" will still surface a paragraph that says "the model failed to generalize")
- **Source-grounded, cited answers** - every answer shows which paper and page it pulled from
- **Conversational memory** - follow-up questions ("what dataset did they use for that?") understand context from earlier in the chat
- **Per-paper summarization** - structured summary (problem / method / findings / significance) for any uploaded paper
- **Runs locally** - vector index is local (FAISS), embeddings are local (sentence-transformers) - only the final answer generation calls an LLM API
- **Dark, editorial-style UI** - custom dark theme with `Sora` (headings) and `Plus Jakarta Sans` (body) fonts instead of default Streamlit styling
- **Free to run** - Groq's free tier + local embeddings means this costs $0 to demo

## Architecture

```
                     ┌─────────────────┐
   PDF uploads  ───▶ │ document_processor│  → clean text, chunk into ~1000-char pieces
                     └────────┬─────────┘
                              ▼
                     ┌─────────────────┐
                     │  vector_store    │  → embed chunks (MiniLM), store in FAISS
                     └────────┬─────────┘
                              ▼
   user question  ───▶  retriever (MMR search, top-k)
                              ▼
                     ┌─────────────────┐
                     │   rag_engine     │  → stuff retrieved chunks + chat history
                     │ (ConversationalRetrievalChain) │   into prompt, call LLM
                     └────────┬─────────┘
                              ▼
                    answer + source citations  ──▶  Streamlit chat UI
```

**Why these choices:**
- **FAISS over a hosted vector DB** - zero infra, runs entirely on your machine, no signup/API key needed just to index documents
- **MMR retrieval instead of plain top-k similarity** - avoids pulling back 5 near-duplicate chunks for the same query; keeps the retrieved context diverse
- **Local embeddings, cloud LLM** - embedding thousands of chunks is where cost/latency adds up, so that stays free and local; only final answer generation (much smaller volume) hits the Groq API
- **Groq over OpenAI** - Groq runs open models (Llama 3.3) on custom LPU hardware, so inference is noticeably faster than typical cloud LLMs, and their free tier is generous enough for a demo/portfolio project with no credit card required
- **Explicit "don't know" instruction in the prompt** - the single biggest lever against hallucination in a RAG system is telling the model it's allowed to say "not in the provided context"

## Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| Vector Store | FAISS |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| LLM | Groq `llama-3.3-70b-versatile` (swappable, free tier) |
| PDF Parsing | pypdf |

## Project Structure

```
research-paper-assistant/
├── app.py                    # Streamlit UI - upload, chat, summary tabs
├── config.py                 # all tunable settings in one place
├── requirements.txt
├── .env.example
├── src/
│   ├── document_processor.py # PDF loading + text cleaning + chunking
│   ├── vector_store.py       # FAISS index build/save/load
│   ├── rag_engine.py         # conversational RAG chain + citation extraction
│   └── summarizer.py         # map-reduce summarization per paper
├── data/                     # uploaded PDFs land here (gitignored)
└── vector_stores/            # saved FAISS indices (gitignored)
```

## Setup & Run

### 1. Clone / unzip and enter the folder
```bash
cd research-paper-assistant
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key
```bash
cp .env.example .env
# then edit .env and paste your key:
# GROQ_API_KEY=gsk-...
```
Get a **free** key at https://console.groq.com/keys — sign up, create a key,
no credit card required. Groq's free tier is generous enough to run this
whole project without paying anything.

> Want to use a different provider instead? Swap `ChatGroq` in
> `src/rag_engine.py` and `src/summarizer.py` for any other LangChain chat
> model (OpenAI, Anthropic, Ollama for fully local/free, Gemini, etc.) - the
> rest of the pipeline doesn't need to change.

### 5. Run the app
```bash
streamlit run app.py
```
This opens the app at `http://localhost:8501`.

### 6. Try it out
1. Go to **Upload & Process**, drop in 1-3 PDF papers, click "Process Papers"
2. Switch to **Chat** and ask something like *"What method did this paper use?"* or *"Compare the datasets used across these papers"*
3. Switch to **Summaries**, pick a paper, and generate a structured summary

## Example Questions to Demo

- "What problem is this paper trying to solve?"
- "Summarize the methodology in 3 sentences"
- "What datasets were used for evaluation?"
- "Did any of these papers report accuracy above 90%?"
- "What are the limitations the authors mention?"

## Possible Extensions

- Swap FAISS for a hosted vector DB (Pinecone/Weaviate) for multi-user, persistent scale
- Add re-ranking (e.g. Cohere rerank) on top of retrieval for higher precision
- Add a "compare papers" mode that explicitly retrieves from each paper separately and contrasts them
- Export chat + citations as a shareable research notes PDF

## Talking Points for Interviews

- **Chunking strategy** - why 1000/150 tokens, why recursive splitting on paragraph boundaries instead of fixed-length slicing
- **Grounding vs hallucination** - how the prompt and "return_source_documents" enforce traceability
- **Retrieval quality** - why MMR over plain cosine similarity top-k, and the diversity/relevance tradeoff
- **Cost/latency tradeoffs** - local embeddings vs API embeddings, and why that split makes sense
- **Where this breaks** - very long papers exceeding chunk retrieval relevance, multi-hop questions needing info from 2+ non-adjacent chunks, and how map-reduce summarization mitigates some of that
