# Hybrid RAG (BM25 + Vector Search)

This project is a Retrieval-Augmented Generation system that combines keyword search and semantic search.

## Approach
1. **Load and chunk:** read PDFs with `pypdf` and split into 200-word chunks with 40-word overlap.
2. **Two indexes:**
   - BM25 (keyword search) with `rank-bm25`
   - FAISS (semantic search) with `all-MiniLM-L6-v2` embeddings
3. **Retrieve:** each retriever returns its top 10 chunks.
4. **Fuse:** the two rankings are merged with Reciprocal Rank Fusion (RRF), where score = sum of 1 / (60 + rank). The top 3 chunks are kept.
5. **Generate:** the chunks and the question go to Llama 3.3 (via the Groq API) to write the answer.

## Why hybrid
BM25 is good at exact words (names, numbers, section titles). Vector search is good at meaning. Combining both gives better retrieval than either one alone.

## Dependencies
Python 3.9+ and the packages in `requirements.txt`: pypdf, sentence-transformers, faiss-cpu, rank-bm25, groq.

## Setup
```
git clone <this-repo-url>
cd rag-hybrid-bm25
pip install -r requirements.txt
```
1. Put one or more PDF files in the `data/` folder (use the same PDFs as the naive RAG repo).
2. Get a free API key from https://console.groq.com and set it:
   - Windows: `set GROQ_API_KEY=your_key`
   - Mac/Linux/Colab: `export GROQ_API_KEY=your_key` (in Colab: `os.environ["GROQ_API_KEY"] = "your_key"`)

## Run
```
python hybrid_rag.py
```
Type a question. The program prints the BM25 and vector rankings, the fused results, and the answer. Type `quit` to stop.

## Document collection


## Sample output
<img width="686" height="431" alt="image" src="https://github.com/user-attachments/assets/fe1fc486-057c-46f7-9a8a-5d89848f4fc7" />

