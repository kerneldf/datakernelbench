from dotenv import load_dotenv
import os
from openai import OpenAI

# Load .env
load_dotenv()

client = OpenAI(
    api_key=os.getenv("LITELLM_API_KEY"),
    base_url=os.getenv("LITELLM_BASE_URL") + "/v1"  # IMPORTANT: usually needs /v1
)

try:
    response = client.responses.create(
        model="aws/claude-sonnet-4-6",  # or whatever model your LiteLLM proxy exposes
        input="How's the weather in Zurich today?"
    )
    print("✅ LiteLLM connection works!")
    print("Response length:", len(response.output))
    print("Response:", response.output[-1].content[0].text)

except Exception as e:
    print("❌ Connection failed:")
    print(e)