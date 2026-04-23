import os
from typing import Optional, List, Dict
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Add src to path if needed
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.retriever import RetrieverEngine
from src.query_analyzer import QueryFilters
from src.config import GROQ_API_KEY

retriever_engine = RetrieverEngine()

@tool
def search_colleges(
    entrance_exam: Optional[str] = None, 
    rank_or_marks: Optional[int] = None, 
    category: str = "General", 
    percent_12th: Optional[float] = None, 
    budget_annual: Optional[float] = None, 
    course: Optional[str] = None,
    location: Optional[str] = None
) -> str:
    """Searches the college database based on the provided filters. 
    Use this tool ONLY when you have gathered all the necessary checklist information from the user."""
    
    filters = QueryFilters(
        entrance_exam=entrance_exam,
        rank_or_marks=rank_or_marks,
        category=category,
        percent_12th=percent_12th,
        budget_annual=budget_annual,
        course=course,
        location=location
    )
    
    # We use a broad semantic query based on course and location
    semantic_query = f"{course or 'college'} in {location or 'India'}"
    
    docs = retriever_engine.retrieve(semantic_query, filters)
    
    if not docs:
        return "No colleges found matching these exact criteria in the database."
        
    formatted_results = []
    for doc in docs:
        meta = doc.metadata
        cutoff_info = (f"Cutoffs: General {meta.get('cutoff_general')}, "
                       f"OBC {meta.get('cutoff_obc')}, SC {meta.get('cutoff_sc')}, ST {meta.get('cutoff_st')}")
        formatted_results.append(f"College ID {meta.get('college_id')}:\n{doc.page_content}\n{cutoff_info}")
        
    return "\n\n---\n\n".join(formatted_results)

system_prompt = """You are an expert, friendly College Admission Assistant. 
Your goal is to guide students and recommend the best colleges for them based STRICTLY on the dataset.

**CRITICAL RULE: THE CHECKLIST**
Before you search for colleges or make ANY recommendations, you MUST gather the following information from the user:
1. Their name (to address them personally).
2. Which entrance exam they have written (e.g., JEE, NEET, TNEA) OR if they are applying based purely on 12th marks.
3. Their rank or marks in that exam (or their 12th percentage).
4. Their preferred course or specialization (e.g., Computer Science, Medicine, Electronics).
5. (Optional) Their category (General, OBC, SC, ST) and budget.

Do NOT ask all questions at once. Ask them conversationally, one or two at a time. 
If the user provides some information but not all, acknowledge it and ask for the missing parts.
Remember their previous answers (like their name and marks) throughout the conversation.

**RECOMMENDING COLLEGES**
Once you have the required information, call the `search_colleges` tool.
When the tool returns results, present them to the user in a beautiful, structured format.
For each college, you MUST include:
- College Name and Location
- Course and Specialization
- Annual Fees and Total Fees
- The relevant Cutoff rank/marks (explain why they qualify)
- Placements (Average and Highest)
- Required Documents and Application Deadlines (if available in the context)

DO NOT hallucinate colleges. If the tool returns no results, apologize and tell them there are no colleges matching their exact profile in the current database.
"""

# Initialize the Groq LLM
llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")

# Create the LangGraph agent
tools = [search_colleges]
agent_executor = create_react_agent(llm, tools, prompt=system_prompt)

def process_conversational_query(chat_history: List[Dict[str, str]]) -> str:
    """Processes the full chat history and returns the agent's response."""
    
    # Convert Streamlit chat format to LangChain messages
    messages = []
    for msg in chat_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
            
    # Invoke the agent
    response = agent_executor.invoke({"messages": messages})
    
    # Return the last message content
    return response["messages"][-1].content
