import os
import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from chromadb.utils import embedding_functions
from .config import DATA_FILE_PATH, CHROMA_PERSIST_DIR

class ChromaDefaultEmbeddings(Embeddings):
    """Wrapper for Chroma's default ONNX embedding function to work with LangChain."""
    def __init__(self):
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.ef(texts)
        
    def embed_query(self, text: str) -> list[float]:
        return self.ef([text])[0]

def ingest_data():
    print(f"Loading data from {DATA_FILE_PATH}...")
    if not os.path.exists(DATA_FILE_PATH):
        raise FileNotFoundError(f"Data file not found at {DATA_FILE_PATH}")
        
    df = pd.read_csv(DATA_FILE_PATH)
    
    documents = []
    
    for idx, row in df.iterrows():
        # Create a descriptive text for semantic search
        content = (
            f"College: {row['college_name']} located in {row['city']}, {row['state']}. "
            f"It is a {row['ownership']} {row['college_type']} college established in {row['established_year']}. "
            f"Course offered: {row['degree_type']} in {row['course']} ({row['course_specialization']}). "
            f"Admissions are based on {row['entrance_exam']} ({row['cutoff_type']}). "
            f"The annual fees are INR {row['fees_annual_inr']} with total fees of INR {row['fees_total_inr']}. "
            f"Placements average at {row['placement_avg_lpa']} LPA with highest at {row['placement_highest_lpa']}. "
            f"Top recruiters include {row['top_recruiters']}. "
            f"Hostel is {'available' if row['hostel_available'] == 'Yes' else 'not available'}. "
            f"Scholarships: {row['scholarship_details']}."
        )
        
        # Metadata must be simple types (str, int, float, bool)
        metadata = {
            "college_id": int(row["college_id"]),
            "college_name": str(row["college_name"]),
            "city": str(row["city"]),
            "state": str(row["state"]),
            "ownership": str(row["ownership"]),
            "course": str(row["course"]),
            "specialization": str(row["course_specialization"]),
            "entrance_exam": str(row["entrance_exam"]),
            "fees_annual": float(row["fees_annual_inr"]),
            "cutoff_general": int(row["cutoff_value_general"]),
            "cutoff_obc": int(row["cutoff_value_obc"]),
            "cutoff_sc": int(row["cutoff_value_sc"]),
            "cutoff_st": int(row["cutoff_value_st"]),
            "min_12th_general": float(row["min_12th_percent_general"]),
            "min_12th_obc": float(row["min_12th_percent_obc"]),
            "min_12th_sc": float(row["min_12th_percent_sc"]),
            "min_12th_st": float(row["min_12th_percent_st"]),
            "placement_avg": float(row["placement_avg_lpa"]),
            "hostel_available": str(row["hostel_available"]),
            "management_quota_available": str(row["management_quota_available"]),
            "document_checklist": str(row["document_checklist"]),
            "application_end_date": str(row["application_end_date"]),
        }
        
        doc = Document(page_content=content, metadata=metadata)
        documents.append(doc)
        
    print(f"Created {len(documents)} documents. Initializing vector database...")
    
    embeddings = ChromaDefaultEmbeddings()
    
    # Store in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR
    )
    
    print(f"Data successfully ingested and saved to {CHROMA_PERSIST_DIR}")

if __name__ == "__main__":
    ingest_data()
