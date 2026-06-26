import pdfplumber
import pandas as pd

# CONFIG
PDF_PATH = r"D:\rag-mcq\data\infosys-ar-25.pdf" 
TARGET_PAGE = 31  # We will inspect this specific page

# Aggressive settings (same as before)
TABLE_SETTINGS = {
    "vertical_strategy": "text", 
    "horizontal_strategy": "text",
    "snap_tolerance": 4,
}

def inspect_page():
    print(f"🕵️‍♀️ Inspecting Page {TARGET_PAGE} of {PDF_PATH}...\n")
    
    with pdfplumber.open(PDF_PATH) as pdf:
        # pdfplumber is 0-indexed, so Page 31 is index 30
        try:
            p = pdf.pages[TARGET_PAGE - 1] 
        except IndexError:
            print(f"❌ Error: PDF only has {len(pdf.pages)} pages.")
            return

        # 1. Check Raw Text (Is the number even there?)
        text = p.extract_text()
        print("--- [RAW TEXT DUMP] ---")
        print(text[:1000]) # Print first 1000 chars
        print("...\n")

        # 2. Check Table Extraction
        print("--- [TABLE EXTRACTION TEST] ---")
        tables = p.find_tables(table_settings=TABLE_SETTINGS)
        
        if not tables:
            print("❌ NO TABLES FOUND on this page with current settings.")
        else:
            print(f"✅ Found {len(tables)} tables.")
            for i, t in enumerate(tables):
                data = t.extract()
                df = pd.DataFrame(data)
                print(f"\nTable {i+1} Preview:")
                print(df.head(5).to_markdown(index=False))

if __name__ == "__main__":
    inspect_page()