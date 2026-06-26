# test_api.py
import os
import google.generativeai as genai
from dotenv import load_dotenv

print("Attempting to test Google AI API...")

try:
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("ERROR: GOOGLE_API_KEY not found in .env file or environment variables.")
    else:
        print("API Key loaded successfully.")
        genai.configure(api_key=api_key)

        print("\nFetching available models...")
        model_list = [m for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]

        if not model_list:
            print("ERROR: No models supporting 'generateContent' found for your API key.")
        else:
            print("SUCCESS! Your API key is working.")
            print("Here are the models you can use:")
            for m in model_list:
                print(f"- {m.name}")

except Exception as e:
    print(f"\nAn unexpected error occurred: {e}")