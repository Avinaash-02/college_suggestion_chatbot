from typing import TypedDict, List, Annotated
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from .query_analyzer import analyze_query, QueryFilters
from .retriever import RetrieverEngine
from .generator import generate_response

class AgentState(TypedDict):
    query: str
    filters: QueryFilters
    documents: List[Document]
    response: str

# Initialize retriever
retriever_engine = RetrieverEngine()

def analyze_node(state: AgentState):
    query = state["query"]
    filters = analyze_query(query)
    return {"filters": filters}

def retrieve_node(state: AgentState):
    query = state["query"]
    filters = state["filters"]
    docs = retriever_engine.retrieve(query, filters)
    return {"documents": docs}

def generate_node(state: AgentState):
    query = state["query"]
    documents = state["documents"]
    response = generate_response(query, documents)
    return {"response": response}

# Build the LangGraph
workflow = StateGraph(AgentState)

workflow.add_node("analyze", analyze_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("analyze")
workflow.add_edge("analyze", "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

def process_query(query: str) -> str:
    """Entry point to process a query through the graph."""
    inputs = {"query": query}
    output = app.invoke(inputs)
    return output["response"]
