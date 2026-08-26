import os
import sys
from dotenv import load_dotenv
from openevolve import run_evolution
from openevolve.config import Config, LLMModelConfig

load_dotenv() 

model_name = "Azure/gpt-4.1-mini"
num_iterations = 50
output_dir = "output_open_evolve_sample"
system_message = "You are a helpful assistant to reduce the execution time of the program while remaining correct."
assert os.getenv("LITELLM_BASE_URL") is not None
assert os.getenv("LITELLM_API_KEY") is not None


open_evolve_config = Config()
open_evolve_config.llm.models = [
    LLMModelConfig(
        api_base=os.getenv("LITELLM_BASE_URL") + "/v1",
        api_key=os.getenv("LITELLM_API_KEY"),
        name=model_name,
    )
]
open_evolve_config.prompt.system_message = system_message

result = run_evolution(
            initial_program="initial_program.py",
            evaluator="evaluator.py",
            config=open_evolve_config,
            iterations=num_iterations,
            output_dir=output_dir,
        )
print(result)