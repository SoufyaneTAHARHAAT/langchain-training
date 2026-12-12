import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model_name = os.getenv("MODEL_NAME", "qwen3.5:4b")
provider = os.getenv("MODEL_PROVIDER", "ollama")

config = {
    "temperature" : 0
}

if provider == "ollama":
    config["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    config["num_ctx"] = 4096

model = init_chat_model(
    model = model_name,
    model_provider = provider,
    **config
)

while True:
    input_text = input("Enter your question here if not enter 'exit': ")
    if input_text.lower() == "exit":
        break
    response = model.invoke(input_text)
    print(response.content)
    print("\n\n")
    print("--------------------------------------------------")


