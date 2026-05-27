import chromadb
from sentence_transformers import SentenceTransformer

# Initialize ChromaDB client
client = chromadb.Client()

# Create collection
collection = client.create_collection(name="enterprise_knowledge")

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Enterprise knowledge base
documents = [
    "Kubernetes is a container orchestration platform.",
    "Docker is used for containerization.",
    "ArgoCD enables GitOps deployments.",
    "Helm is a Kubernetes package manager.",
    "Azure OpenAI provides enterprise AI services.",
    "FastAPI is used for high-performance Python APIs.",
    "CI/CD automates software delivery pipelines.",
    "Vector databases store embeddings for semantic search."
]

# Generate embeddings
embeddings = embedding_model.encode(documents).tolist()

# Store documents in ChromaDB
for idx, doc in enumerate(documents):

    collection.add(
        documents=[doc],
        embeddings=[embeddings[idx]],
        ids=[str(idx)]
    )

# Semantic search function
def search_knowledge(query):

    query_embedding = embedding_model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2
    )

    return results["documents"][0]