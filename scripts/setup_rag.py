"""
RAG Setup Script
Loads documents, chunks them, embeds them, and stores in ChromaDB.
"""
import chromadb
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


def main():
    print("Loading documents...")
    loader = TextLoader("../data/runbooks.md")
    docs = loader.load()
    print(f"Loaded {len(docs)} document(s)")

    # Chunk documents into smaller pieces
    print("Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")

    # Load embedding model (small, fast, runs on CPU)
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Create ChromaDB collection
    print("Creating vector store...")
    client = chromadb.PersistentClient(path="../models/chromadb")

    # Delete existing collection if it exists
    try:
        client.delete_collection("sre_runbooks")
    except Exception:
        pass

    collection = client.create_collection(
        name="sre_runbooks",
        metadata={"hnsw:space": "cosine"},
    )

    # Embed and store chunks
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedder.encode(texts).tolist()
    ids = [f"chunk_{i}" for i in range(len(texts))]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
    )

    print(f"Stored {len(texts)} chunks in ChromaDB")

    # Test a query
    print("\nTesting retrieval...")
    test_query = "How do I fix high memory usage?"
    query_embedding = embedder.encode([test_query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=3)
    print(f"Query: {test_query}")
    print(f"Top result: {results['documents'][0][0][:200]}...")
    print("\nRAG setup complete!")


if __name__ == "__main__":
    main()
