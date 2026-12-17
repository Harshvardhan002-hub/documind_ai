
from src.vector_store import create_vector_store, search_similar_chunks
from src.embeddings import load_embedding_model

# Step 1: Load embedding model
model = load_embedding_model()

# Step 2: Connect to existing ChromaDB
collection = create_vector_store()

# Step 3: Ask a question
question = "How do computers learn from data?"

# Step 4: Search relevant chunks
results = search_similar_chunks(collection, question, model)

# Step 5: Display results
print("Your question:", question)

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}:")
    print("Page:", results["metadatas"][0][i]["page"])
    print("Text:", document)
