
from src.pdf_loader import load_pdf
from src.chunker import create_chunks

# Load PDF
pages_data = load_pdf("documents/sample.pdf")

# Create chunks
chunks = create_chunks(pages_data)

# Display results
print("Total pages:", len(pages_data))
print("Total chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nPage number:", chunks[0]["page"])
