from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import pickle

PDF_PATH = "data/infosys-ar-25.pdf"
FAISS_FOLDER = "vectorstore"

# Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# Embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Build vectorstore
db = FAISS.from_documents(chunks, embeddings)

# Save properly
db.save_local(FAISS_FOLDER)
