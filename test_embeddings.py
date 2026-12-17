
from src.embeddings import load_embedding_model

# Load embedding model
model = load_embedding_model()

# Sample sentences
sentences = [
    "Python is a programming language.",
    "Machine learning helps computers learn from data."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Display results
print("Total sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

print("\nFirst sentence embedding:")
print(embeddings[0])
