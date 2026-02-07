from flask import Flask, render_template, request
import os
from dotenv import load_dotenv

from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.helper import download_embeddings
from src.prompt import system_prompt


# -----------------------------
# App Setup
# -----------------------------

app = Flask(__name__)
load_dotenv()


# -----------------------------
# Global (Lazy Loaded)
# -----------------------------

rag_chain = None


# -----------------------------
# Build RAG Pipeline (Lazy)
# -----------------------------

def build_rag_chain():
    print("🧠 Initializing RAG pipeline...")

    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    if not PINECONE_API_KEY or not GOOGLE_API_KEY:
        raise ValueError("API Keys not found in environment variables")

    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

    # Load embeddings
    embeddings = download_embeddings()

    # Connect to Pinecone
    index_name = "medical-chatbot"

    docsearch = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )

    retriever = docsearch.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2}
    )

    # Gemini Model
    chat_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        max_output_tokens=512
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    chain = (
        {
            "context": retriever,
            "input": RunnablePassthrough(),
        }
        | prompt
        | chat_model
        | StrOutputParser()
    )

    print("✅ RAG pipeline ready")

    return chain


# -----------------------------
# Routes
# -----------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/get", methods=["POST"])
def chat():
    global rag_chain

    msg = request.form.get("msg")

    if not msg:
        return "No input provided"

    # Lazy load RAG
    if rag_chain is None:
        rag_chain = build_rag_chain()

    print("User:", msg)

    response = rag_chain.invoke(msg)

    print("Bot:", response)

    return str(response)


# -----------------------------
# Run Server
# -----------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 8000))

    print(f"🚀 Starting server on port {port}")

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
