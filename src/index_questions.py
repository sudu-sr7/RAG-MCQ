import os
import fitz
import pdfplumber
import pandas as pd
import json
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ========== CONFIG ==========
PDF_PATH = r"D:\rag-mcq\data\infosys-ar-25.pdf"   # <<-- change if needed
VECTOR_DIR = "vectorstore/index"
TABLES_JSON = os.path.join(VECTOR_DIR, "extracted_tables.json")
os.makedirs(VECTOR_DIR, exist_ok=True)

def extract_page_texts(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        pages.append({"page": i, "text": page.get_text().strip()})
    return pages


def get_nearby_title_for_table(p_page, tbl_bbox, max_above_px=120):
    x0, top, x1, bottom = tbl_bbox
    words = p_page.extract_words(use_text_flow=True)
    cand = [w for w in words if w["bottom"] <= top and (top - w["bottom"]) <= max_above_px]
    if not cand:
        return None
    cand_sorted = sorted(cand, key=lambda w: (w["top"], w["x0"]))
    rows = []
    current_row = [cand_sorted[0]]
    for w in cand_sorted[1:]:
        if abs(w["top"] - current_row[-1]["top"]) <= 6:
            current_row.append(w)
        else:
            rows.append(current_row)
            current_row = [w]
    rows.append(current_row)
    rows_sorted = sorted(rows, key=lambda r: max(w["bottom"] for w in r), reverse=True)
    title_row = rows_sorted[0]
    title = " ".join(w["text"] for w in title_row).strip()
    if len(title) < 3 or title.lower().startswith("page"):
        return None
    return title


def extract_tables_with_metadata(pdf_path):
    results = []
    with pdfplumber.open(pdf_path) as pdf:
        for p_idx, p in enumerate(pdf.pages, start=1):
            try:
                found = p.find_tables()
            except Exception:
                found = []
            for t_id, table_obj in enumerate(found):
                try:
                    table = table_obj.extract()
                except Exception:
                    table_list = p.extract_tables()
                    if not table_list:
                        continue
                    table = table_list[0]
                try:
                    df = pd.DataFrame(table)
                    first_row = df.iloc[0].tolist()
                    if all(cell not in (None, "") for cell in first_row):
                        df.columns = first_row
                        df = df[1:].reset_index(drop=True)
                    else:
                        df.columns = [f"col_{i}" for i in range(len(df.columns))]
                except Exception:
                    df = pd.DataFrame(table)
                    df.columns = [f"col_{i}" for i in range(len(df.columns))]
                try:
                    md = df.to_markdown(index=False)
                except Exception:
                    headers = list(df.columns)
                    rows = df.fillna("").astype(str).values.tolist()
                    md_lines = []
                    md_lines.append("| " + " | ".join(headers) + " |")
                    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                    for r in rows:
                        md_lines.append("| " + " | ".join("" if (c is None) else str(c) for c in r) + " |")
                    md = "\n".join(md_lines)

                bbox = getattr(table_obj, "bbox", None)
                title = None
                if bbox is not None:
                    title = get_nearby_title_for_table(p, bbox)
                results.append({
                    "page": p_idx,
                    "table_id": t_id,
                    "bbox": bbox,
                    "columns": [str(c) for c in df.columns.tolist()],
                    "rows": df.fillna("").astype(str).values.tolist(),
                    "markdown": md,
                    "title": title
                })
    return results


def build_documents_from_pages_and_tables(page_texts, tables):
    docs = []
    for p in page_texts:
        header = f"[PAGE] page:{p['page']}"
        docs.append(f"{header}\n\n{p['text']}")
    for t in tables:
        title = t.get("title") or ""
        header = f"[TABLE_FULL] page:{t['page']} id:{t['table_id']} title:{title}"
        docs.append(f"{header}\n\n{t['markdown']}")
        cols = t["columns"]
        for r_idx, row in enumerate(t["rows"]):
            kv_pairs = []
            for c, v in zip(cols, row):
                kv_pairs.append(f"{c.strip()}: {v.strip()}")
            row_text = " | ".join(kv_pairs)
            header_row = f"[TABLE_ROW] page:{t['page']} table:{t['table_id']} row:{r_idx} title:{title}"
            doc = f"{header_row}\n\n{row_text}"
            docs.append(doc)
    return docs

def main():
    print(f"📄 Reading PDF: {PDF_PATH}")
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    page_texts = extract_page_texts(PDF_PATH)
    print(f"✔ Extracted text for {len(page_texts)} pages.")

    print("📊 Extracting tables using pdfplumber.find_tables() ...")
    tables = extract_tables_with_metadata(PDF_PATH)
    print(f"✔ Found {len(tables)} tables.")

    # save tables JSON for inspection
    with open(TABLES_JSON, "w", encoding="utf8") as f:
        json.dump({"extracted_at": datetime.utcnow().isoformat(), "tables": tables}, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved tables JSON to: {TABLES_JSON}")

    print("🔧 Building documents...")
    docs = build_documents_from_pages_and_tables(page_texts, tables)
    print(f"🔢 Total raw documents (pages + tables + rows): {len(docs)}")

    print("✂ Splitting into chunks (keeping table rows intact)...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    split_texts = []
    for d in docs:
        if d.startswith("[TABLE_ROW]") or d.startswith("[TABLE_FULL]"):
            split_texts.append(d)
        else:
            split_texts.extend(splitter.split_text(d))
    print(f"📦 Total chunks created: {len(split_texts)}")

    print("🧠 Initializing HuggingFace embeddings (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("📍 Creating FAISS index from chunks...")
    db = FAISS.from_texts(split_texts, embeddings)

    print("💾 Saving FAISS index to:", VECTOR_DIR)
    db.save_local(VECTOR_DIR)

    print("🎉 Indexing complete.")

if __name__ == "__main__":
    main()
