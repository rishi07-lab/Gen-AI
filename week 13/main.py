documents = [
    "A transformer uses self-attention to understand relationships between tokens.",

    "Multi-head attention allows a transformer to learn different relationships between words.",

    "BERT is an encoder-only transformer model used for language understanding tasks.",

    "GPT is a decoder-only transformer model that generates text using next-token prediction.",

    "RAG combines information retrieval with large language models to generate grounded answers.",

    "TF-IDF represents documents using term frequency and inverse document frequency.",

    "BM25 is a ranking algorithm used for keyword-based information retrieval.",

    "Sentence Transformers generate dense embeddings for sentences and paragraphs.",

    "Vector databases store embeddings and support similarity search.",

    "Chunking divides large documents into smaller text segments for retrieval."
]

document_ids = [f"D{i+1}" for i in range(len(documents))]

print("Total documents:", len(documents))

for doc_id, doc in zip(document_ids, documents):
    print(doc_id, ":", doc)



queries = [
    "How does attention help a transformer understand context?",
    "What is the difference between BERT and GPT?",
    "How can we retrieve relevant information for RAG?",
    "Explain keyword-based information retrieval.",
    "How are sentence embeddings stored and searched?"
]


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Create TF-IDF model
tfidf = TfidfVectorizer()

# Convert documents into vectors
tfidf_vectors = tfidf.fit_transform(documents)

def tfidf_search(query, top_k=3):

    query_vector = tfidf.transform([query])

    scores = cosine_similarity(
        query_vector,
        tfidf_vectors
    )[0]

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "document_id": document_ids[idx],
            "score": round(float(scores[idx]), 4),
            "text": documents[idx]
        })

    return results

print(tfidf_search(queries[0]))


from rank_bm25 import BM25Okapi

# Tokenize documents
tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

# Build BM25 index
bm25 = BM25Okapi(tokenized_docs)

def bm25_search(query, top_k=3):

    query_tokens = query.lower().split()

    scores = bm25.get_scores(query_tokens)

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "document_id": document_ids[idx],
            "score": round(float(scores[idx]), 4),
            "text": documents[idx]
        })

    return results

print(bm25_search(queries[0]))


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load pretrained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate document embeddings
document_embeddings = model.encode(
    documents,
    convert_to_numpy=True
)

print("Embedding shape:", document_embeddings.shape)


def semantic_search(query, top_k=3):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "document_id": document_ids[idx],
            "score": round(float(scores[idx]), 4),
            "text": documents[idx]
        })

    return results

print(semantic_search(queries[0]))


for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    print("\nTF-IDF RESULTS")
    for result in tfidf_search(query):
        print(result)

    print("\nBM25 RESULTS")
    for result in bm25_search(query):
        print(result)

    print("\nSENTENCE TRANSFORMER RESULTS")
    for result in semantic_search(query):
        print(result)


import pandas as pd

comparison = []

for query in queries:

    tfidf_result = tfidf_search(query, top_k=1)[0]
    bm25_result = bm25_search(query, top_k=1)[0]
    semantic_result = semantic_search(query, top_k=1)[0]

    comparison.append({
        "Query": query,
        "TF-IDF Top Result": tfidf_result["document_id"],
        "BM25 Top Result": bm25_result["document_id"],
        "Sentence Transformer Top Result": semantic_result["document_id"]
    })

comparison_df = pd.DataFrame(comparison)

print(comparison_df.to_string(index=False)) 