from src.query_analyzer import analyze_query
from src.retriever import RetrieverEngine
from src.generator import generate_response

query = "Suggest engineering colleges for JEE rank 10000 under 2 lakhs"
filters = analyze_query(query)
print("EXTRACTED FILTERS:", filters)

retriever = RetrieverEngine()
docs = retriever.retrieve(query, filters)
print("RETRIEVED DOCS COUNT:", len(docs))
for d in docs:
    print(d.metadata)

context_str = "\n\n".join([f"College ID {doc.metadata.get('college_id', 'Unknown')}:\n{doc.page_content}" for doc in docs])
print("CONTEXT STR:\n", context_str)

response = generate_response(query, docs)
print("FINAL RESPONSE:", response)
