"""
This is the heart of the app - takes a user question, retrieves relevant
chunks across whichever papers are loaded, and asks the LLM to answer
using ONLY that retrieved context. Also keeps chat history so follow-up
questions ("what about their second experiment?") actually work.
"""

from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

import config

# This prompt is doing most of the heavy lifting for answer quality.
# Being explicit that it should say "I don't know" instead of guessing
# cuts down hallucination a LOT compared to the default LangChain prompt.
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""You are a research assistant helping someone understand academic papers.
Answer the question using ONLY the context below. If the answer isn't in the
context, say you don't know rather than guessing - don't make anything up.
When relevant, mention which paper/section the information came from.

Chat history so far:
{chat_history}

Context from the papers:
{context}

Question: {question}

Answer (be specific, cite the source paper when possible):""",
)


def build_qa_chain(vector_store):
    """Assemble the conversational RAG chain: retriever + memory + LLM."""
    llm = ChatGroq(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GROQ_API_KEY,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    retriever = vector_store.as_retriever(
        search_type="mmr", search_kwargs={"k": config.TOP_K_CHUNKS, "fetch_k": 20}
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
    )
    return chain


def ask_question(chain, question: str):
    """Run a query through the chain and return a clean answer + citation list."""
    result = chain.invoke({"question": question})

    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        tag = (doc.metadata.get("source"), doc.metadata.get("page"))
        if tag in seen:
            continue
        seen.add(tag)
        sources.append(
            {
                "paper": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
                "snippet": doc.page_content[:220].strip() + "...",
            }
        )

    return {
        "answer": result["answer"],
        "sources": sources,
    }
