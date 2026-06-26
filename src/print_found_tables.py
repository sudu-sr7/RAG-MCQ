# src/print_found_tables.py
import json, re, os

TABLES_JSON = r"vectorstore/index/extracted_tables.json"

if not os.path.exists(TABLES_JSON):
    print("extracted_tables.json not found at", TABLES_JSON)
    raise SystemExit(1)

with open(TABLES_JSON, encoding="utf8") as f:
    data = json.load(f)

tables = data.get("tables", [])
keywords = ["revenue", "profit", "financial", "income", "consolidated", "highlights"]

matches = []
for t in tables:
    text = " ".join([t.get("title") or "", t.get("markdown") or ""]).lower()
    if any(kw in text for kw in keywords):
        matches.append(t)

if not matches:
    print("No matching tables found with keywords:", keywords)
else:
    for i, t in enumerate(matches, start=1):
        print("="*80)
        print(f"[{i}] page: {t.get('page')}  table_id: {t.get('table_id')}  title: {t.get('title')}")
        print("-"*80)
        print(t.get("markdown")[:4000])   # print first 4k chars
        print()
