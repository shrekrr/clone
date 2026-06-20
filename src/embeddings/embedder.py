from sentence_transformers import SentenceTransformer

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded!")


chunks = [
    {
        "chunk_id": "page_1",
        "page": 1,
        "text": "John Doe Income 85000"
    },
    {
        "chunk_id": "page_2",
        "page": 2,
        "text": "Checking Account Balance 25000"
    }
]

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(texts)

print("Number of vectors:", len(embeddings))
print("Vector dimension:", len(embeddings[0]))