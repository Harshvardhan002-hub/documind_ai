
from src.pdf_loader import load_pdf
from src.chunker import create_chunks
from src.embeddings import load_embedding_model
from src.vector_store import (
    create_vector_store,
    add_chunks_to_store,
    search_similar_chunks
)
from src.prompt import create_prompt
from src.llm import generate_answer


# STEP 1: Load PDF
print("Loading PDF...")
pages_data = load_pdf("documents/sample.pdf")


# STEP 2: Create text chunks
print("Creating chunks...")
chunks = create_chunks(pages_data)


# STEP 3: Load embedding model
print("Loading embedding model...")
model = load_embedding_model()


# STEP 4: Connect to ChromaDB
print("Connecting to ChromaDB...")
collection = create_vector_store()


# STEP 5: Store PDF chunks
if collection.count() == 0:
    print("Storing PDF chunks...")
    add_chunks_to_store(collection, chunks, model)


# STEP 6: Set your question
question = "What is Machine Learning?"

print("\nYour question:", question)


# STEP 7: Search relevant PDF chunks
print("\nSearching PDF...")
results = search_similar_chunks(
    collection,
    question,
    model
)


# STEP 8: Prepare PDF context
context = ""

for i, document in enumerate(results["documents"][0]):

    page = results["metadatas"][0][i]["page"]

    context += f"\nPage {page}:\n{document}\n"


# STEP 9: Create prompt
prompt = create_prompt(context, question)


# STEP 10: Generate AI answer
print("\nGenerating AI answer...")
answer = generate_answer(prompt)


# STEP 11: Display answer
print("\n========== AI ANSWER ==========")
print(answer)


# STEP 12: Display PDF sources
print("\n========== PDF SOURCES ==========")

print("\n========== PDF SOURCES ==========")

unique_pages = sorted(set(
    metadata["page"]
    for metadata in results["metadatas"][0]
))

for page in unique_pages:
    print("Page:", page)