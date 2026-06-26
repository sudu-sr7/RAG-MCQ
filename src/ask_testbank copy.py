import pickle
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

FAISS_PATH = "vectorstore"
PICKLE_PATH = "vectorstore/index.pkl"

print("📘 Infosys RAG System Ready!\n")

print("📦 Loading FAISS index...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

try:
    db = FAISS.load_local(
        FAISS_PATH,
        embeddings=embeddings,
        index_name="index",
        allow_dangerous_deserialization=True
    )
except ValueError as e:
    print("⚠️ Failed to load FAISS index — likely a version/format mismatch.")
    print("Try rebuilding the index with the current environment by running:")
    print("    py src\\index_questions.py")
    raise

retriever = db.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="phi3")

while True:
    query = input("❓ Your question: ")
    if query.lower() in ["exit", "quit"]:
        break

    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are an Infosys Annual Report Assistant.
Answer based strictly on the context.

Context:
{context}

Question: {query}

Answer:
"""

    response = llm.invoke(prompt)
    print("\n🧠 Answer:", response.content, "\n")
