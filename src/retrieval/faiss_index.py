from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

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

embeddings = np.array(embeddings).astype("float32")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("FAISS index created")
print("Vectors stored:", index.ntotal)