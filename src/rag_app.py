from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.llms import HuggingFaceHub

def load_index(index_path="faiss_question_index"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    return vector_store

def retrieve_context(vector_store, query, k=3):
    docs = vector_store.similarity_search(query, k=k)
    context_text = "\n\n".join([doc.page_content for doc in docs])
    return context_text

def build_prompt():
    template = """
You are a financial assistant. Use ONLY the context below to answer the question.
If the answer is not present in the context, say "The information is not available in the report."

Context:
{context}

Question:
{question}

Answer:
"""
    return PromptTemplate(input_variables=["context", "question"], template=template)

def answer_question(context, question):
    llm = HuggingFaceHub(
        repo_id="google/flan-t5-large",
        model_kwargs={"temperature": 0.2, "max_length": 256}
    )

    prompt = build_prompt()
    formatted_prompt = prompt.format(context=context, question=question)

    return llm(formatted_prompt)

def main():
    print("Financial Report Assistant Ready!")
    print("Ask a question (or type 'exit')")

    vector_store = load_index()

    while True:
        user_q = input("\n❓ Your question: ").strip()
        if user_q.lower() == "exit":
            break

        try:
            context = retrieve_context(vector_store, user_q)
            if not context:
                print("No relevant sections found in the document.")
                continue

            response = answer_question(context, user_q)
            print("\n🧠 Answer:", response)

        except Exception as e:
            print("\nError:", str(e))

if __name__ == "__main__":
    main()
