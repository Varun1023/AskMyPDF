"""
embeddings.py
-------------
Turns text chunks into embeddings and searches them with FAISS.

Key ideas:
* An EMBEDDING is a list of numbers (a vector) that represents the meaning
  of a piece of text. Texts with similar meaning get similar vectors.
* FAISS is a library that quickly finds the vectors closest to a given vector.
* We use a small model that runs locally (no API key or internet needed
  after the first download).
"""

import faiss
import numpy as np
import streamlit as st

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast model (about 90 MB) that creates 384-number vectors


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.

    @st.cache_resource keeps ONE copy of the model in memory and shares it between
    all users and reruns, so it is not reloaded every time (saves time and RAM).
    device="cpu" makes sure no GPU memory is requested on free hosting.
    """
    from sentence_transformers import SentenceTransformer  # imported here because it is slow to import

    return SentenceTransformer(MODEL_NAME, device="cpu")


def _embed(texts: list[str], model) -> np.ndarray:
    """Convert a list of texts into a float32 array of normalized vectors."""
    vectors = model.encode(
        texts,
        batch_size=16,  # small batches keep peak memory low
        convert_to_numpy=True,
        normalize_embeddings=True,  # makes every vector length 1 (needed for cosine similarity)
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")  # FAISS requires float32


def build_faiss_index(chunks: list[dict], model) -> faiss.Index:
    """
    Create a FAISS index from the text chunks.

    The position of each vector in the index is the same as the position
    of the chunk in the `chunks` list, so we can find the chunk (and its
    page number) again after a search.
    """
    if not chunks:
        raise ValueError("There are no text chunks to index.")

    vectors = _embed([chunk["text"] for chunk in chunks], model)

    # IndexFlatIP compares vectors using the inner product. Because the vectors
    # are normalized, the inner product equals the cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search_index(question: str, index: faiss.Index, chunks: list[dict], model, top_k: int = 4) -> list[dict]:
    """
    Find the chunks that are most similar to the question.

    Returns:
        A list of the best matches (most similar first):
        [{"text": "...", "page": 3, "score": 0.62}, ...]
    """
    question_vector = _embed([question], model)
    k = min(top_k, len(chunks))
    scores, positions = index.search(question_vector, k)

    results = []
    for score, position in zip(scores[0], positions[0]):
        if position == -1:  # FAISS returns -1 when there is no result
            continue
        chunk = chunks[int(position)]
        results.append({"text": chunk["text"], "page": chunk["page"], "score": float(score)})
    return results
