import os
import json
import random
import time 
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("models/gemini-pro-latest")


def load_chunks(path="data/chunks.jsonl"):
    with open(path, "r", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def generate_mcq_from_context(context):
    prompt = f"""
You are a computer science instructor.

From the following text, create ONE multiple-choice question in JSON format.

Text:
\"\"\"{context}\"\"\"

The JSON output should have this exact format:
{{
  "question": "...",
  "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
  "answer": "A",
  "bloom_level": "Remembering"  // or "Understanding", or "Applying"
}}
Output only the JSON.
"""
    response = model.generate_content(prompt)
    text = response.text
    try:
        return json.loads(text)
    except:
        import re
        match = re.search(r"(\{.*\})", text, re.S)
        return json.loads(match.group(1)) if match else None


def generate_mcqs(n=5, output="outputs/mcqs.json"):
    os.makedirs("outputs", exist_ok=True)
    chunks = load_chunks()
    samples = random.sample(chunks, min(n, len(chunks)))
    results = []

    for i, chunk in enumerate(samples):
        print(f"Generating Q{i+1}...")
        mcq = generate_mcq_from_context(chunk["text"])
        if mcq:
            mcq["source_chunk_id"] = chunk["id"]
            results.append(mcq)

        if i < len(samples) - 1:
            print("Waiting for 31 seconds to avoid exceeding rate limit...")
            time.sleep(31)

    with open(output, "w", encoding="utf8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} MCQs to {output}")


if __name__ == "__main__":
    generate_mcqs(6)