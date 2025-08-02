from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
import pickle

def load_and_prepare_dataset(limit=5000):
    dataset = load_dataset("sharjeelyunus/github-issues-dataset", split="train")
    dataset = dataset.filter(lambda x: "bug" in x["labels"])  # Filter bug issues
    df = pd.DataFrame(dataset[:limit])
    df = df[["title", "body"]].dropna()
    df["text"] = df["title"] + ". " + df["body"]
    return df

def generate_embeddings(texts):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model.encode(texts, convert_to_tensor=False)

def build_index(df):
    embeddings = generate_embeddings(df["text"].tolist())
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, "index.faiss")
    df.to_pickle("issues.pkl")
    print("✅ FAISS index built and saved.")

if __name__ == "__main__":
    df = load_and_prepare_dataset()
    build_index(df)
