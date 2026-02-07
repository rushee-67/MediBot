from dotenv import load_dotenv
import os

from src.helper import (
    load_pdf,
    filter_to_minimal_docs,
    text_split,
    download_embeddings,
)

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore


# Load environment variables
load_dotenv()


# Get API Key
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("❌ PINECONE_API_KEY not found in .env file")


# Load and process PDFs
print("📄 Loading documents...")

extracted_data = load_pdf(data="data/")
filter_data = filter_to_minimal_docs(extracted_data)
text_chunks = text_split(filter_data)

print(f"✅ Loaded {len(text_chunks)} chunks")


# Load embeddings
print("🧠 Loading embeddings...")

embeddings = download_embeddings()


# Initialize Pinecone
print("🔌 Connecting to Pinecone...")

pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medical-chatbot"


# Create index if not exists
if not pc.has_index(index_name):

    print("📌 Creating new Pinecone index...")

    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region=os.getenv("PINECONE_REGION", "us-east-1"),
        ),
    )

    print("✅ Index created")


# Connect to index
index = pc.Index(index_name)


# Check index status
stats = index.describe_index_stats()
total_vectors = stats["total_vector_count"]


# Upload if empty
if total_vectors == 0:

    print("📥 Index empty. Uploading documents...")

    PineconeVectorStore.from_documents(
        documents=text_chunks,
        embedding=embeddings,
        index_name=index_name,
    )

    print("✅ Ingestion complete")

else:

    print(f"📡 Index already has {total_vectors} vectors. Skipping upload.")

    PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings,
    )

    print("✅ Connected to Pinecone")
