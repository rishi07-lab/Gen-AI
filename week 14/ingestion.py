import fitz

def load_pdf(file_path):
    pdf = fitz.open(file_path)
    pages = []

    for page_number, page in enumerate(pdf):
        text = page.get_text()

        pages.append({
            "page_number": page_number + 1,
            "text": text
        })

    return pages


pages = load_pdf("documents/GenAI_Notes.pdf")

print(pages[0]["text"])


import re

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


document_metadata = {
    "file_name": "GenAI_Notes.pdf",
    "subject": "Generative AI",
    "course": "GenAI",
    "uploaded_by": "Faculty"
}


def create_chunks(text, chunk_size=50, overlap=10):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")

db = client["university_rag"]
collection = db["course_documents"]

all_records = []

for page in pages:

    cleaned = clean_text(page["text"])

    chunks = create_chunks(
        cleaned,
        chunk_size=50,
        overlap=10
    )

    for i, chunk in enumerate(chunks):

        record = {
            "file_name": "GenAI_Notes.pdf",
            "subject": "Generative AI",
            "page_number": page["page_number"],
            "chunk_id": i + 1,
            "text": chunk
        }

        all_records.append(record)

if all_records:
    collection.insert_many(all_records)

print("Documents stored successfully!")