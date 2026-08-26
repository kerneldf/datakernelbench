import os
import openai
from dotenv import load_dotenv

load_dotenv()

rits_api_key = os.getenv("RITS_API_KEY")
rits_base_url = os.getenv("RITS_BASE_URL")

MODEL_NAMES = [
    "mistralai/Devstral-2-123B-Instruct-2512", # 1 (123B) (25-12)
    "openai/gpt-oss-120b", # 5 (120B/5B) (25-08)
    "openai/gpt-oss-20b",
    "ibm-granite/granite-4.1-30b",
    "ibm-granite/granite-4.1-8b",
    "Qwen/Qwen3.5-397B-A17B-FP8", # 2 (397B/17B) (26-02)
    "Qwen/Qwen3-Next-80B-A3B-Thinking",
    "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "deepseek-ai/DeepSeek-V3.2", # failed
    "deepseek-ai/DeepSeek-V4-Flash", # 3 (284B/13B) (26-04)
    "moonshotai/Kimi-K2.5", # dropped (1T/32B) (26-01) due to repeated run time errors
    "MiniMaxAI/MiniMax-M2.5", # 4 (230B/10B) (26-02)
    "zai-org/GLM-4.6V",
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4",
    "SWE-bench/SWE-agent-LM-32B",
    "microsoft/phi-4-reasoning"
]

custom_urls = {
    "mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/mistral-large-3-675b-2512-fp4/v1",
    "mistralai/Devstral-2-123B-Instruct-2512": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/devstral-2-123b-2512/v1",
    "microsoft/phi-4": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/microsoft-phi-4/v1",
    "zai-org/GLM-4.6V": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/zai-org-glm-4-6v/v1",
    "moonshotai/Kimi-K2.5": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/moonshotai-kimi-k2-5/v1"
}

PROMPT = "What is the capital of Tamil Nadu?"


def rits_url_for_model(model_name: str) -> str:
    if model_name in custom_urls:
        return custom_urls[model_name]
    suffix = model_name.rsplit("/", 2)[-1].lower().replace(".", "-")
    return f"{rits_base_url}/{suffix}/v1"


CHOSEN_MODELS = {
    "mistralai/Devstral-2-123B-Instruct-2512": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/devstral-2-123b-2512/v1",  # 1 (123B) (25-12)
    "moonshotai/Kimi-K2.5": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/moonshotai-kimi-k2-5/v1",  # dropped (1T/32B) (26-01) due to repeated run time errors
    "Qwen/Qwen3.5-397B-A17B-FP8": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/qwen3-5-397b-a17b-fp8/v1",  # 2 (397B/17B) (26-02)
    "deepseek-ai/DeepSeek-V4-Flash": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/deepseek-v4-flash/v1",  # 3 (284B/13B) (26-04)
    "MiniMaxAI/MiniMax-M2.5": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/minimax-m2-5/v1",  # 4 (230B/10B) (26-02)
    "openai/gpt-oss-120b": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/gpt-oss-120b/v1",  # 5 (120B/5B) (25-08)
}

status_results = {}
for model_name in MODEL_NAMES:
    rits_url = rits_url_for_model(model_name)

    client = openai.OpenAI(
        api_key="unused",  
        base_url=rits_url,
        default_headers={'RITS_API_KEY': rits_api_key}
    )

    try:
        completion = client.responses.create(
            model=model_name,
            input=PROMPT,
            temperature=0.0,
        )
        result = completion.output[-1].content[0].text
        status_results[model_name] = {
            "status": "ok",
            "result": result
            }
    except Exception as e:
        status_results[model_name] = {
            "status": "fail",
            "error": type(e).__name__
        }

    print(f"model: {model_name}")
    print(f"RITS URL: {rits_url}")
    print(f"status: {status_results[model_name]['status']}")
    # if status_results[model_name]['status'] == "fail":
    #     print(f"error: {status_results[model_name]['error']}")
    # else:
    #     print(f"result: {status_results[model_name]['result']}")
    print("=" * 100)

    # completion = client.chat.completions.create(
    #     model=model_name,
    #     messages=[{"role": "user", "content": PROMPT}],
    #     temperature=0.0,
    # )
    # result = completion.choices[0].message.content
    # print(result)
    # print("-" * 100)
