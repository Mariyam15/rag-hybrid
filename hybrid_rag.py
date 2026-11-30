"""Hybrid RAG: BM25 (keyword) + vector search, merged with Reciprocal Rank Fusion."""
import glob
import os
import re

import faiss
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
CANDIDATES = 10   # how many results each retriever returns
TOP_K = 3         # final chunks sent to the LLM
RRF_K = 60
LLM_MODEL = "llama-3.3-70b-versatile"


def load_documents():
    pages = []
    for path in glob.glob(os.path.join(DATA_DIR, "*.pdf")):
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"source": os.path.basename(path), "page": i + 1, "text": text})
    return pages


def chunk_documents(pages):
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for p in pages:
        words = p["text"].split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS])
            if piece:
                chunks.append({"source": p["source"], "page": p["page"], "text": piece})
    return chunks


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def build_indexes(chunks, model):
    """Build both a BM25 index and a FAISS vector index."""
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return bm25, index


def bm25_search(query, bm25):
    scores = bm25.get_scores(tokenize(query))
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:CANDIDATES]


def vector_search(query, index, model):
    q = model.encode([query], normalize_embeddings=True)
    _, ids = index.search(q, CANDIDATES)
    return list(ids[0])


def rrf_fuse(rankings):
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over each ranking."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]


def generate(query, selected, chunks):
    context = "\n\n".join(
        f"[{chunks[i]['source']} p.{chunks[i]['page']}]\n{chunks[i]['text']}"
        for i, _ in selected
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content


def main():
    pages = load_documents()
    print(f"Loaded {len(pages)} pages")
    chunks = chunk_documents(pages)
    print(f"Created {len(chunks)} chunks")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    bm25, index = build_indexes(chunks, model)
    print("BM25 and FAISS indexes built\n")

    while True:
        query = input("Question (or 'quit'): ").strip()
        if query.lower() in {"quit", "exit", ""}:
            break
        kw = bm25_search(query, bm25)
        vec = vector_search(query, index, model)
        fused = rrf_fuse([kw, vec])

        print("\nBM25 top 3 chunk ids:  ", kw[:3])
        print("Vector top 3 chunk ids:", vec[:3])
        print("\n--- Fused results (RRF) ---")
        for rank, (i, score) in enumerate(fused, 1):
            c = chunks[i]
            print(f"{rank}. chunk {i} | {c['source']} p.{c['page']} | RRF {score:.4f}")
            print(f"   {c['text'][:200]}...")
        print("\n--- Answer ---")
        print(generate(query, fused, chunks), "\n")


if __name__ == "__main__":
    main()
