import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

FAISS_DIR = "vectorstore/index"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("🔍 Inspecting Page 31 Data...")
try:
    db = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
    all_docs = list(db.docstore._dict.values())
except Exception as e:
    print(f"❌ Error: {e}")
    exit()

# Filter specifically for Page 31 chunks
page_31_chunks = [d for d in all_docs if "page:31" in d.page_content]

if not page_31_chunks:
    print("❌ No chunks found for Page 31! (Did the indexer run correctly?)")
else:
    print(f"✔ Found {len(page_31_chunks)} chunks for Page 31.\n")
    
    # Print them all to find "Total Equity"
    for i, chunk in enumerate(page_31_chunks):
        print(f"--- Chunk {i+1} ---")
        print(chunk.page_content)
        print("-" * 30 + "\n")

    # Automatic Check
    full_text = " ".join([d.page_content for d in page_31_chunks])
    if "87,332" in full_text:
        print("\n✅ SUCCESS: The number '87,332' IS in the database!")
        print("The issue is retrieval ranking. I have the fix.")
    else:
        print("\n❌ FAILURE: The number '87,332' is NOT in the database.")
        print("The issue is the PDF extractor (rows were cut off).")