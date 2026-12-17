
from src.pdf_loader import load_pdf
from src.chunker import create_chunks
from src.embeddings import load_embedding_model
from src.vector_store import create_vector_store, add_chunks_to_store

# Step 1: Load PDF
pages_data = load_pdf("documents/sample.pdf")

# Step 2: Create chunks
chunks = create_chunks(pages_data)

# Step 3: Load embedding model
model = load_embedding_model()

# Step 4: Create vector database
collection = create_vector_store()

# Step 5: Store chunks
add_chunks_to_store(collection, chunks, model)

# Step 6: Check stored records
print("Total stored chunks:", collection.count())
