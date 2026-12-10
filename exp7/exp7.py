
import PyPDF2

# Load the PDF document
file = open("heatwave.pdf", "rb")

pdf_reader = PyPDF2.PdfReader(file)

# Extract text from PDF
text = ""

for page in pdf_reader.pages:
    text += page.extract_text() or ""

print("Extracted Text:")
print(text)

# Divide text into smaller chunks
chunk_size = 500

chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# Print all chunks
print("\nTotal Number of Chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print("\nChunk", i + 1)
    print(chunk)

# Close the PDF file
file.close()
