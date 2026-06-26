import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
if "GOOGLE_API_KEY" not in os.environ:
    raise ValueError("Google API Key not found. Please create a .env file.")

KNOWLEDGE_BASE = """
The Apollo 11 mission, launched on July 16, 1969, was the first mission to land humans on the Moon.
The crew consisted of three astronauts: Commander Neil Armstrong, Lunar Module Pilot Buzz Aldrin, and Command Module Pilot Michael Collins.
On July 20, 1969, Armstrong and Aldrin landed the lunar module "Eagle" in the Sea of Tranquility.
Armstrong was the first human to step onto the lunar surface, famously saying, "That's one small step for [a] man, one giant leap for mankind."
Collins remained in orbit around the Moon in the command module "Columbia" while Armstrong and Aldrin were on the surface.
The mission was a resounding success and a major victory for the United States in the Space Race.
"""

def main():
    print("--- 🚀 RAG Pipeline Demo ---")

    print("\n[Phase 1] Indexing the knowledge base...")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=30)
    chunks = text_splitter.split_text(KNOWLEDGE_BASE)
    print(f"Document split into {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings)
    print("Chunks embedded and indexed in a FAISS vector store.")

    print("\n[Phase 2] Running a query...")

    user_question = "Who piloted the command module and stayed in orbit?"
    print(f"User Question: \"{user_question}\"")

    retrieved_docs = vector_store.similarity_search(user_question, k=2)
    retrieved_context = "\n".join([doc.page_content for doc in retrieved_docs])
    print("\n--- Retrieved Context ---")
    print(retrieved_context)
    print("------------------------")

    prompt_template = """
    You are a helpful assistant. Answer the question based ONLY on the context provided below.

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    # --- THIS LINE IS THE FIX ---
    llm = ChatGoogleGenerativeAI(model="models/gemini-pro-latest")
    
    final_prompt = prompt.format(context=retrieved_context, question=user_question)
    
    print("\n--- Generating Final Answer ---")
    response = llm.invoke(final_prompt)
    final_answer = response.content
    print(f"Answer: {final_answer}")

if __name__ == "__main__":
    main()