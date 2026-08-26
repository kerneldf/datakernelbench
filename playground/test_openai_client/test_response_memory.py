import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

model_names = ["aws/claude-opus-4-7", "gcp/gemini-3.1-pro-preview", "azure/gpt-5.5"]
client = OpenAI(
    base_url=os.getenv("LITELLM_BASE_URL") + "/v1",
    api_key=os.getenv("LITELLM_API_KEY")
)

def test_model_approaches(model_name):
    print(f"\n🚀 TESTING MODEL: {model_name}")
    
    # --- APPROACH 1: PREVIOUS_RESPONSE_ID (Stateful) ---
    print(f"\n--- Approach 1: previous_response_id ---")
    try:
        res1 = client.responses.create(
            model=model_name,
            input="My favorite color is emerald green."
        )
        
        res2 = client.responses.create(
            model=model_name,
            previous_response_id=res1.id,
            input="What is my favorite color?"
        )
        
        if "emerald green" in res2.output_text.lower():
            print("✅ STATEFUL SUCCESS: Server handles history via ID.")
        else:
            print("❌ STATEFUL FAILED: ID accepted but context lost.")
    except Exception as e:
        print(f"⚠️ STATEFUL ERROR: {e}")

    # --- APPROACH 2: MANUAL HISTORY (Client-side management) ---
    print(f"\n--- Approach 2: Manual History (Items Array) ---")
    try:
        # Step 1: First Turn
        input_turn_1 = "My favorite city is Chennai. Remember it."
        res_a = client.responses.create(
            model=model_name,
            input=input_turn_1
        )

        # Step 2: Build manual history for next call
        # The 'input' parameter can take a list of Items
        history = [
            {"type": "message", "role": "user", "content": input_turn_1},
            {"type": "message", "role": "assistant", "content": res_a.output_text},
            {"type": "message", "role": "user", "content": "What is my favorite city?"}
        ]

        res_b = client.responses.create(
            model=model_name,
            input=history  # Passing the full list of items
        )

        if "chennai" in res_b.output_text.lower():
            print("✅ MANUAL SUCCESS: Manual history injection worked.")
        else:
            print(res_b.output_text)
            print("❌ MANUAL FAILED: History sent but model ignored it.")
    except Exception as e:
        print(f"⚠️ MANUAL ERROR: {e}")

if __name__ == "__main__":
    for model in model_names:
        test_model_approaches(model)
        print("="*60)