"""
Summarization is kept separate from the QA chain on purpose - summarizing
a whole paper needs to look at ALL its chunks, not just the top-k
retrieved for a question, so it's a different access pattern entirely.

Using map_reduce: summarize each chunk (or small groups of chunks) first,
then combine those into one final summary. Works well even for long
papers that would blow past the context window if sent in one go.
"""

from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain.prompts import PromptTemplate

import config

MAP_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""Summarize the key points of this excerpt from a research paper.
Focus on: what problem it addresses, methods used, and any findings mentioned.
Keep it concise (3-4 sentences).

Excerpt:
{text}

Summary:""",
)

COMBINE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""You are combining partial summaries of the same research paper into
one coherent summary. Structure it as:

**Problem/Motivation:** ...
**Method:** ...
**Key Findings:** ...
**Why it matters:** ...

Partial summaries:
{text}

Final structured summary:""",
)


def summarize_paper(chunks):
    """chunks should be all chunks belonging to ONE paper (filter by
    metadata['source'] before calling this)."""
    llm = ChatGroq(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GROQ_API_KEY,
    )

    chain = load_summarize_chain(
        llm,
        chain_type="map_reduce",
        map_prompt=MAP_PROMPT,
        combine_prompt=COMBINE_PROMPT,
    )

    result = chain.invoke({"input_documents": chunks})
    return result["output_text"]


def filter_chunks_by_source(all_chunks, source_name):
    return [c for c in all_chunks if c.metadata.get("source") == source_name]
