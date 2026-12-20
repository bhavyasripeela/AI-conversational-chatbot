import json
import os
from google import genai
from dotenv import load_dotenv

from mainv2 import generate_with_retry
load_dotenv()
model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_MODEL = "gemini-3.5-flash-lite"
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
if os.path.exists("history.json"):
    with open("history.json", "r") as file:
        history = json.load(file)
else:
    history = []
    
while True:
    user_input = input("You: ")
    if user_input=='exit':
        break
    user_message = {
    "role": "user",
    "parts": [{"text": user_input}]
}

    pending_contents = history + [user_message]
    response = client.models.generate_content(
    model=model,
    contents=pending_contents
)
    print("AI:", response.text)
    history.append(user_message)
    history.append(
    {
        "role": "model",
        "parts": [
            {
                "text": response.text
            }
        ]
    }
)
    with open("history.json", "w") as file:


        json.dump(history, file, indent=4)
