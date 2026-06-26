import os, json
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import Chroma


def ingest(pdf_path: str, persist_dir: str = "chroma_db"):
    print("Loading PDF:", pdf_path)
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    os.makedirs("data", exist_ok=True)
    with open("data/chunks.jsonl", "w", encoding="utf8") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"id": i, "text": c.page_content}) + "\n")

    print(f"Created {len(chunks)} chunks.")

    print("Creating embeddings...")
    #model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c.page_content for c in chunks]
    #embeddings = model.encode(texts, show_progress_bar=True)

    from langchain_community.embeddings import HuggingFaceEmbeddings
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_texts(texts, embedding=embedding_model, persist_directory=persist_dir)
    vectordb.persist()
    print("Chroma DB persisted to", persist_dir)

if __name__ == "__main__":
    ingest("D:/rag-mcq/data/MIT6_0001F16_Lec7.pdf.pdf")

