import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

chat = client.chats.create(
    model="gemini-3.8-flash"
)

response = chat.send_message(
    "My favorite programming language is Python."
)

print("AI:", response.text)

response = chat.send_message(
    "What is my favorite programming language?"
)

print("AI:", response.text)