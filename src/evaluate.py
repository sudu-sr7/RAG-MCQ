# src/evaluate.py
import os
import json
import re
import time
import random
import traceback
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("models/gemini-pro-latest")


def load_mcqs(path="outputs/mcqs.json"):
    with open(path, "r", encoding="utf8") as f:
        return json.load(f)


def load_chunk(chunk_id, path="data/chunks.jsonl"):
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            data = json.loads(line)
            if data["id"] == chunk_id:
                return data["text"]
    return ""


def evaluate_answer(question_obj, user_answer):
    context = load_chunk(question_obj["source_chunk_id"])
    prompt = f"""
This is a question at the "{question_obj['bloom_level']}" level of Bloom's Taxonomy.
Evaluate this user's answer based on the provided context.

Context:
\"\"\"{context}\"\"\"

Question: {question_obj['question']}
Options: {question_obj['options']}
Correct answer: {question_obj['answer']}
User answer: {user_answer}

Return JSON with this exact format:
{{
  "correct": true or false,
  "feedback": "short explanation for why the user's answer is correct or incorrect",
  "explanation": "2–3 line conceptual explanation of the correct answer based on the context"
}}
"""
    response = model.generate_content(prompt)
    text = response.text
    try:
        return json.loads(text)
    except:
        match = re.search(r"(\{.*\})", text, re.S)
        return json.loads(match.group(1)) if match else None


if __name__ == "__main__":
    mcqs = load_mcqs()
    if mcqs:
        print(f"Found {len(mcqs)} MCQs to evaluate. Starting loop...")
        try:
            for i, question_to_evaluate in enumerate(mcqs):
                possible_answers = ["A", "B", "C", "D"]
                user_selected_option = random.choice(possible_answers)

                print(f"\n--- Evaluating Question {i+1}/{len(mcqs)} ---")
                print(f"Bloom's Level: {question_to_evaluate.get('bloom_level', 'N/A')}")
                print(f"Question: {question_to_evaluate['question']}")
                for option in question_to_evaluate['options']:
                    print(option)
                print("-" * 20)
                print(f"User chose: {user_selected_option}")
                print(f"Correct answer is: {question_to_evaluate['answer']}")
                print("--- AI Evaluation Result ---")

                evaluation_result = evaluate_answer(question_to_evaluate, user_selected_option)

                if evaluation_result:
                    print(json.dumps(evaluation_result, indent=2))
                else:
                    print("Could not get a valid evaluation from the AI.")

                if i < len(mcqs) - 1:
                    print(f"\n[INFO] Pausing for 31 seconds to respect API rate limit...")
                    time.sleep(31)
                    print("[INFO] ...Resuming.")

            print("\n--- Evaluation Complete ---")

        except Exception as e:
            print(f"\n!!!!!! AN UNEXPECTED ERROR OCCURRED !!!!!!")
            print(f"An error occurred after completing question {i+1}.")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e}")
            print("--- FULL ERROR TRACEBACK ---")
            traceback.print_exc()

    else:
        print("No MCQs found in outputs/mcqs.json. Please run generate_mcqs.py first.")