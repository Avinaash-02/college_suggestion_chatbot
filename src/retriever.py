import onnxruntime
import tokenizers
from typing import List, Dict, Any
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from chromadb.utils import embedding_functions

from .config import CHROMA_PERSIST_DIR
from .query_analyzer import QueryFilters

class ChromaDefaultEmbeddings(Embeddings):
    """Wrapper for Chroma's default ONNX embedding function to work with LangChain."""
    def __init__(self):
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.ef(texts)
        
    def embed_query(self, text: str) -> List[float]:
        return self.ef([text])[0]

class RetrieverEngine:
    def __init__(self):
        self.embeddings = ChromaDefaultEmbeddings()
        self.vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=self.embeddings
        )

    def retrieve(self, query: str, filters: QueryFilters, top_k: int = 5) -> List[Document]:
        """Hybrid retrieval: Uses metadata filters (exact match/range) and semantic search."""
        
        # Build ChromaDB metadata filter dynamically
        chroma_filter = {}
        conditions = []

        if filters.entrance_exam:
            # Simple substring matching or exact matching based on dataset
            # E.g. If user says 'JEE', we might want to match 'JEE Main'. 
            # In Chroma, we can only do exact matches or $in. For simplicity, we can do semantic search and let LLM decide, 
            # OR we try to exact match if it's a clear known exam. 
            # Let's skip strict exact match for exam in Chroma to avoid missing partial matches (e.g. 'JEE' vs 'JEE Main'),
            # but we can filter max budget and cutoffs strictly.
            pass

        if filters.budget_annual:
            conditions.append({"fees_annual": {"$lte": filters.budget_annual}})
            
        if filters.rank_or_marks:
            # We assume user wants colleges where their rank <= cutoff_rank.
            # But wait, lower rank is better. So cutoff_rank >= user_rank.
            # E.g., user rank 40000. Cutoff is 45000. 45000 >= 40000 (User qualifies).
            category_key = f"cutoff_{filters.category.lower()}"
            # If category is not in our known list, default to general
            if category_key not in ["cutoff_general", "cutoff_obc", "cutoff_sc", "cutoff_st"]:
                category_key = "cutoff_general"
            conditions.append({category_key: {"$gte": filters.rank_or_marks}})

        if filters.percent_12th:
            # min_12th_percent <= user_percent
            category_key = f"min_12th_{filters.category.lower()}"
            if category_key not in ["min_12th_general", "min_12th_obc", "min_12th_sc", "min_12th_st"]:
                category_key = "min_12th_general"
            conditions.append({category_key: {"$lte": filters.percent_12th}})

        if len(conditions) == 1:
            chroma_filter = conditions[0]
        elif len(conditions) > 1:
            chroma_filter = {"$and": conditions}

        print("CHROMA FILTER:", chroma_filter)
        
        # Perform similarity search with filters
        if chroma_filter:
            docs = self.vectorstore.similarity_search(query, k=top_k, filter=chroma_filter)
        else:
            docs = self.vectorstore.similarity_search(query, k=top_k)
            
        return docs
