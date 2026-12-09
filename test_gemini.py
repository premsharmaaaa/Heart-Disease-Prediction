import tomllib
from google import genai

# Read the API key without displaying it
with open(".streamlit/secrets.toml", "rb") as f:
    secrets = tomllib.load(f)

api_key = secrets["GEMINI_API_KEY"].strip()

print("API key loaded:", bool(api_key))
print("API key length:", len(api_key))

try:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Say hello in one short sentence."
    )

    print("\nSUCCESS!")
    print("Gemini response:")
    print(response.text)

except Exception as e:
    print("\nGEMINI ERROR:")
    print(type(e).__name__)
    print(str(e))