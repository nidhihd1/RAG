import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("LLM_API_KEY") or os.environ["GEMINI_API_KEY"],
    base_url=os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
)
for m in client.models.list():
    print(m.id)