from typing import Optional
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from .config import GROQ_API_KEY

class QueryFilters(BaseModel):
    """Filters extracted from the user's query regarding college admissions."""
    entrance_exam: Optional[str] = Field(default=None, description="The entrance exam mentioned, e.g., 'JEE', 'NEET', 'TNEA', 'Merit'.")
    rank_or_marks: Optional[int] = Field(default=None, description="The user's rank or marks in the entrance exam.")
    category: Optional[str] = Field(default="General", description="The user's category: 'General', 'OBC', 'SC', 'ST', 'EWS', 'PWD'. Default is 'General' if not mentioned.")
    percent_12th: Optional[float] = Field(default=None, description="The user's 12th standard percentage.")
    budget_annual: Optional[float] = Field(default=None, description="The maximum annual fees the user is willing to pay in INR. E.g. 'under 1 lakh' -> 100000.")
    course: Optional[str] = Field(default=None, description="The preferred course or specialization, e.g., 'CSE', 'MBBS', 'Computer Science'.")
    location: Optional[str] = Field(default=None, description="Preferred city or state for the college.")

# Prompt to extract details
extraction_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert college admission counselor assistant. Your task is to extract relevant filtering criteria from the user's query to help search the database. Extract exam, rank, category, course, budget, etc., if present. If something is not mentioned, leave it empty."),
    ("human", "{query}")
])

def analyze_query(query: str) -> QueryFilters:
    """Analyzes user query and extracts structured filters."""
    llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")
    structured_llm = llm.with_structured_output(QueryFilters)
    chain = extraction_prompt | structured_llm
    return chain.invoke({"query": query})
