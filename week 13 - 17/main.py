"""
Course Material RAG Lab
Run: python main.py
Choose an experiment from the menu.
MongoDB must be running for ingestion.
Ollama is optional; without it, the RAG endpoint returns an extractive answer.
"""

import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import chromadb

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DATABASE = "course_rag_lab"
MONGO_COLLECTION = "course_chunks"

MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# One model is used for creating and searching embeddings.
print("Loading sentence-transformer model...")
embedding_model = SentenceTransformer(MODEL_NAME)


def load_documents():
    """Read every .txt file in the data folder."""
    documents = []
    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({"source": file_path.name, "text": text})
    return documents


def clean_text(text):
    """Remove extra spaces and unwanted line breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text, chunk_size=120, overlap=30):
    """Split text into word chunks. The overlap keeps context between chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap

    return chunks


def prepare_chunks(chunk_size=120, overlap=30):
    """Load, clean, add metadata and split documents into chunks."""
    all_chunks = []

    for document in load_documents():
        cleaned = clean_text(document["text"])
        pieces = split_into_chunks(cleaned, chunk_size, overlap)

        for number, piece in enumerate(pieces):
            all_chunks.append({
                "id": str(uuid.uuid4()),
                "source": document["source"],
                "chunk_number": number,
                "text": piece
            })

    return all_chunks


def save_chunks_to_mongodb(chunks):
    """Store chunk text and metadata in MongoDB."""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        collection = client[MONGO_DATABASE][MONGO_COLLECTION]
        collection.delete_many({})
        if chunks:
            collection.insert_many(chunks)
        client.close()
        print(f"Saved {len(chunks)} chunks in MongoDB.")
    except Exception as error:
        print("\nMongoDB connection failed.")
        print("Start MongoDB and try again.")
        print("Details:", error)


def read_chunks_from_mongodb():
    """Read chunks from MongoDB."""
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    collection = client[MONGO_DATABASE][MONGO_COLLECTION]
    chunks = list(collection.find({}, {"_id": 0}))
    client.close()
    return chunks


def experiment_1_compare_search():
    """Compare Sentence Transformers, TF-IDF and BM25."""
    documents = load_documents()
    texts = [clean_text(d["text"]) for d in documents]
    names = [d["source"] for d in documents]

    if not texts:
        print("No .txt files found in the data folder.")
        return

    query = input("Enter a course-material query: ").strip()
    if not query:
        print("Please enter a query.")
        return

    # Sentence Transformers
    doc_vectors = embedding_model.encode(texts, normalize_embeddings=True)
    query_vector = embedding_model.encode([query], normalize_embeddings=True)
    embedding_scores = np.dot(doc_vectors, query_vector[0])

    # TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    tfidf_query = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(tfidf_query, tfidf_matrix)[0]

    # BM25
    tokenized_docs = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(query.lower().split())

    results = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    for method, scores in results:
        print(f"\n{method} results:")
        for index in np.argsort(scores)[::-1][:3]:
            print(f"  {names[index]} | score = {scores[index]:.4f}")


def experiment_2_ingestion():
    """Run the ingestion pipeline and save chunks in MongoDB."""
    chunks = prepare_chunks(chunk_size=120, overlap=30)
    if not chunks:
        print("No course documents found. Add .txt files inside data/.")
        return
    print(f"Created {len(chunks)} chunks.")
    save_chunks_to_mongodb(chunks)


def create_chroma_collection(chunks, collection_name="course_material"):
    """Create a persistent Chroma collection and add document embeddings."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete the old collection so the experiment starts cleanly.
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    if chunks:
        texts = [item["text"] for item in chunks]
        vectors = embedding_model.encode(
            texts, normalize_embeddings=True
        ).tolist()

        collection.add(
            ids=[item["id"] for item in chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[
                {
                    "source": item["source"],
                    "chunk_number": int(item["chunk_number"])
                }
                for item in chunks
            ]
        )

    return collection


def experiment_3_hnsw():
    """Compare Chroma HNSW results with exact cosine-similarity results."""
    chunks = prepare_chunks()
    if len(chunks) < 2:
        print("Add more course material before running this experiment.")
        return

    collection = create_chroma_collection(chunks)
    query = input("Enter a query for HNSW testing: ").strip()
    if not query:
        print("Please enter a query.")
        return

    vectors = embedding_model.encode(
        [item["text"] for item in chunks],
        normalize_embeddings=True
    )
    query_vector = embedding_model.encode(
        [query], normalize_embeddings=True
    )[0]

    k = min(3, len(chunks))

    start = time.perf_counter()
    exact_scores = np.dot(vectors, query_vector)
    exact_ids = [chunks[i]["id"] for i in np.argsort(exact_scores)[::-1][:k]]
    exact_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=k
    )
    chroma_time = (time.perf_counter() - start) * 1000
    approximate_ids = result["ids"][0]

    recall = len(set(exact_ids) & set(approximate_ids)) / k

    print(f"\nExact search time: {exact_time:.3f} ms")
    print(f"Chroma search time: {chroma_time:.3f} ms")
    print(f"Recall@{k}: {recall:.3f}")
    print("Note: on a small dataset, exact and HNSW results may be identical.")


# Small example relevance set for the supplied course-material files.
# Edit these query terms and source names for your own course materials.
EVALUATION_SET = [
    {
        "query": "What is retrieval augmented generation?",
        "relevant_sources": ["rag_basics.txt"]
    },
    {
        "query": "How does TF-IDF represent documents?",
        "relevant_sources": ["information_retrieval.txt"]
    },
    {
        "query": "What is multi-head attention?",
        "relevant_sources": ["transformers.txt"]
    }
]


def retrieve_from_chunks(query, chunks, k=3):
    """Simple exact vector retrieval used for evaluation."""
    texts = [item["text"] for item in chunks]
    if not texts:
        return []

    vectors = embedding_model.encode(texts, normalize_embeddings=True)
    query_vector = embedding_model.encode(
        [query], normalize_embeddings=True
    )[0]
    scores = np.dot(vectors, query_vector)
    indexes = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in indexes]


def calculate_hit_rate_and_mrr(chunks, k=3):
    """Calculate Hit Rate@K and Mean Reciprocal Rank."""
    hit_count = 0
    reciprocal_ranks = []

    for item in EVALUATION_SET:
        results = retrieve_from_chunks(item["query"], chunks, k)
        relevant = item["relevant_sources"]

        rank_found = 0
        for rank, result in enumerate(results, start=1):
            if result["source"] in relevant:
                rank_found = rank
                break

        if rank_found:
            hit_count += 1
            reciprocal_ranks.append(1 / rank_found)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hit_count / len(EVALUATION_SET)
    mrr = sum(reciprocal_ranks) / len(EVALUATION_SET)
    return hit_rate, mrr


def experiment_4_evaluate():
    """Compare chunk sizes and k values using Hit Rate and MRR."""
    print("\nChunk size and retrieval-k measurement")
    print("Chunk sizes: 80, 120, 180 words")
    print("k values: 1, 3, 5")

    for chunk_size in [80, 120, 180]:
        chunks = prepare_chunks(chunk_size=chunk_size, overlap=20)
        print(f"\nChunk size = {chunk_size}")
        for k in [1, 3, 5]:
            hit_rate, mrr = calculate_hit_rate_and_mrr(
                chunks, k=min(k, len(chunks))
            )
            print(
                f"k={k} | Hit Rate@k={hit_rate:.3f} | MRR={mrr:.3f}"
            )

    print("\nChoose the chunk size and k that give good Hit Rate and MRR.")
    print("The best values depend on your own course documents and queries.")


def make_context(results):
    """Build context and citation labels from retrieved chunks."""
    context_parts = []
    citations = []

    for number, item in enumerate(results, start=1):
        label = f"[{number}]"
        context_parts.append(f"{label} {item['text']}")
        citations.append({
            "citation": label,
            "source": item["source"],
            "chunk_number": item["chunk_number"]
        })

    return "\n\n".join(context_parts), citations


def generate_grounded_answer(question, context):
    """Ask a local Ollama model to answer using only the supplied context."""
    prompt = f"""
Answer the question using only the context below.
If the answer is not in the context, say:
"I could not find this information in the course material."
Do not add outside facts. Add citation labels such as [1] after claims.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=90
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except Exception:
        # Simple fallback: return retrieved text rather than inventing an answer.
        if not context:
            return "I could not find this information in the course material."
        return (
            "Local Ollama was not available. Here is the retrieved course "
            "material to help answer the question:\n" + context
        )


def rag_answer(question, k=3):
    """Retrieve context, generate an answer and return source citations."""
    chunks = prepare_chunks()
    results = retrieve_from_chunks(question, chunks, k=k)
    context, citations = make_context(results)

    if not results:
        return {
            "question": question,
            "answer": "No course material was found.",
            "citations": []
        }

    answer = generate_grounded_answer(question, context)
    return {
        "question": question,
        "answer": answer,
        "citations": citations
    }


def experiment_5_api():
    """Start a small FastAPI RAG endpoint."""
    try:
        import uvicorn
        from fastapi import FastAPI
        from pydantic import BaseModel
    except ImportError:
        print("Install FastAPI and Uvicorn: pip install fastapi uvicorn")
        return

    app = FastAPI(title="Course Material RAG API")

    class QuestionRequest(BaseModel):
        question: str
        k: int = 3

    @app.post("/ask")
    def ask_question(request: QuestionRequest):
        return rag_answer(request.question, k=max(1, min(request.k, 10)))

    print("\nStarting API at http://127.0.0.1:8000")
    print("Open http://127.0.0.1:8000/docs to test the endpoint.")
    uvicorn.run(app, host="127.0.0.1", port=8000)


def main():
    while True:
        print("\n========== COURSE MATERIAL RAG LAB ==========")
        print("1. Compare Sentence Transformers, TF-IDF and BM25")
        print("2. Ingestion pipeline and MongoDB storage")
        print("3. Chroma indexing: HNSW recall and latency")
        print("4. Evaluate Hit Rate@K and MRR")
        print("5. Start RAG API with citations")
        print("0. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            experiment_1_compare_search()
        elif choice == "2":
            experiment_2_ingestion()
        elif choice == "3":
            experiment_3_hnsw()
        elif choice == "4":
            experiment_4_evaluate()
        elif choice == "5":
            experiment_5_api()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 0 to 5.")


if __name__ == "__main__":
    main()
