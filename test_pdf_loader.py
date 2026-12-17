
from src.pdf_loader import load_pdf

pdf_path = "documents/sample.pdf"

data = load_pdf(pdf_path)

print("Total pages:", len(data))

print("\nFirst page text:")
print(data[0]["text"])
