import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

FAISS_DIR = "vectorstore/index"

print("📘 Infosys Table-aware RAG Ready!")
print("📦 Loading FAISS index...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 6})
llm = ChatOllama(model="phi3:mini", temperature=0.0)

BASE_PROMPT = """
You are an assistant answering questions using ONLY the provided CONTEXT.
If the answer is not present in the context, reply exactly:
"Not available in the provided report context."

Context:
{context}

Question:
{question}

Answer:
"""

def pretty_print_retrieved(docs):
    print("\n--- Retrieved chunks (top results) ---")
    for i, d in enumerate(docs, start=1):
        text = d.page_content.strip()
        header_line = text.splitlines()[0] if text else ""
        body = "\n".join(text.splitlines()[1:]).strip()
        tag = "PARA"
        if header_line.startswith("[TABLE_ROW]"):
            tag = "TABLE_ROW"
        elif header_line.startswith("[TABLE_FULL]"):
            tag = "TABLE_FULL"
        elif header_line.startswith("[PAGE]"):
            tag = "PAGE"
        meta = header_line.replace("[TABLE_ROW]", "").replace("[TABLE_FULL]", "").replace("[PAGE]", "").strip()
        print(f"\n[{i}] {tag} -- {meta}")
        if tag == "TABLE_ROW":
            print("  " + body.replace(" | ", "  |  "))
        elif tag == "TABLE_FULL":
            print("  " + body[:2000].replace("\n", " ") + ("..." if len(body) > 2000 else ""))
        else:
            preview = body[:800].replace("\n", " ")
            print("  " + preview + ("..." if len(body) > 800 else ""))


def get_context_from_docs(docs):
    parts = []
    for d in docs:
        text = d.page_content.strip()
        header_line = text.splitlines()[0] if text else ""
        body = "\n".join(text.splitlines()[1:]).strip()
        if header_line.startswith("[TABLE_ROW]") or header_line.startswith("[TABLE_FULL]"):
            parts.append(text)
        else:
            parts.append(header_line + "\n\n" + (body[:1200] + ("..." if len(body) > 1200 else "")))
    return "\n\n".join(parts)


while True:
    q = input("\n❓ Your question: ")
    if q.lower() in ["exit", "quit"]:
        print("👋 Exiting.")
        break

    docs = retriever.invoke(q)
    pretty_print_retrieved(docs)

    context_text = get_context_from_docs(docs)
    prompt = BASE_PROMPT.format(context=context_text, question=q)

    resp = llm.invoke(prompt)
    print("\n🧠 Answer:\n")
    print(resp.content)




