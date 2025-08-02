import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("index.faiss")

with open("issues.pkl", "rb") as f:
    issues = pickle.load(f)

def search_issues(query, top_k=5):
    q_embedding = model.encode([query]).astype("float32")
    D, I = index.search(q_embedding, top_k)
    return issues.iloc[I[0]]
