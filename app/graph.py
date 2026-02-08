import logging
from typing import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import GROQ_API_KEY, TOP_K
from app.indexer import search_documents
from app.prompts import GRADE_PROMPT, RAG_PROMPT, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    question: str
    documents: list[dict]
    filtered_documents: list[dict]
    answer: str
    sources: list[dict]


def get_llm() -> ChatGroq:
    return ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )


def retrieve(state: GraphState) -> GraphState:
    """Retrieve relevant documents from ChromaDB."""
    logger.info("Retrieving documents for: %s", state["question"])
    docs = search_documents(state["question"], top_k=TOP_K)
    return {**state, "documents": docs}


def grade_documents(state: GraphState) -> GraphState:
    """Grade retrieved documents for relevance."""
    logger.info("Grading %d documents", len(state["documents"]))
    llm = get_llm()
    filtered = []

    for doc in state["documents"]:
        prompt = GRADE_PROMPT.format(
            document=doc["content"],
            question=state["question"],
        )
        response = llm.invoke(prompt)
        grade = response.content.strip().lower()

        if "да" in grade or "yes" in grade:
            filtered.append(doc)
            logger.info("Relevant: %s (score: %.3f)", doc["metadata"].get("title", ""), doc["score"])
        else:
            logger.info("Not relevant: %s", doc["metadata"].get("title", ""))

    # If no documents passed grading, use top 3 by score anyway
    if not filtered and state["documents"]:
        filtered = sorted(state["documents"], key=lambda d: d["score"], reverse=True)[:3]
        logger.info("No docs passed grading, using top 3 by score")

    return {**state, "filtered_documents": filtered}


def generate(state: GraphState) -> GraphState:
    """Generate answer using filtered documents."""
    logger.info("Generating answer with %d documents", len(state["filtered_documents"]))
    llm = get_llm()

    context = "\n\n---\n\n".join(
        f"[{doc['metadata'].get('title', 'Документ')}]\n{doc['content']}"
        for doc in state["filtered_documents"]
    )

    prompt = RAG_PROMPT.format(context=context, question=state["question"])
    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ])

    sources = []
    seen_sources = set()
    for doc in state["filtered_documents"]:
        source = doc["metadata"].get("source", "")
        if source not in seen_sources:
            seen_sources.add(source)
            sources.append({
                "title": doc["metadata"].get("title", ""),
                "filename": source,
                "url": doc["metadata"].get("url", ""),
            })

    return {
        **state,
        "answer": response.content,
        "sources": sources,
    }


def build_graph() -> StateGraph:
    """Build the LangGraph RAG pipeline."""
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


# Compiled graph instance
rag_graph = build_graph()


def ask_question(question: str) -> dict:
    """Run the RAG pipeline for a question."""
    initial_state: GraphState = {
        "question": question,
        "documents": [],
        "filtered_documents": [],
        "answer": "",
        "sources": [],
    }

    result = rag_graph.invoke(initial_state)

    return {
        "question": result["question"],
        "answer": result["answer"],
        "sources": result["sources"],
    }
