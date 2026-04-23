from typing import List
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from .config import GROQ_API_KEY

generator_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert College Admission Counselor. 
You must answer the user's query based on the provided context.
The context contains information about various colleges, including their entrance exams, fees, and rank cutoffs.
If a college's entrance exam (e.g. JEE Main) matches the user's query (e.g. JEE), you can assume it's a match.
If the context provides the necessary information to recommend colleges, provide a formatted response.
If the context is empty or doesn't have relevant colleges, politely state that you cannot find any matching colleges in the dataset.

When recommending colleges, use the following format:

Top Colleges for your profile:

1. [College Name]
   - Course: [Degree] in [Course] ([Specialization])
   - Location: [City], [State]
   - Cutoff: [Cutoff Rank/Marks] (Category mentioned)
   - Fees: INR [Annual Fees]/year
   - Placement: [Avg Placement] LPA avg

Reason:
[Briefly explain why this matches the user's query (e.g. within budget, cutoff matches, location matches)]

Context information:
{context}
"""),
    ("human", "{query}")
])

def generate_response(query: str, documents: List[Document]) -> str:
    """Generates the final response based on retrieved documents."""
    llm = ChatGroq(temperature=0, groq_api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")
    chain = generator_prompt | llm
    
    # Format context including metadata
    context_parts = []
    for doc in documents:
        meta = doc.metadata
        cutoff_info = (f"Cutoffs: General {meta.get('cutoff_general')}, "
                       f"OBC {meta.get('cutoff_obc')}, SC {meta.get('cutoff_sc')}, ST {meta.get('cutoff_st')}")
        context_parts.append(f"College ID {meta.get('college_id', 'Unknown')}:\n{doc.page_content}\n{cutoff_info}")
        
    context_str = "\n\n".join(context_parts)
    
    response = chain.invoke({"query": query, "context": context_str})
    return response.content
