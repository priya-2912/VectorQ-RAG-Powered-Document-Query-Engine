import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Print all models available to your key
for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(m.name)