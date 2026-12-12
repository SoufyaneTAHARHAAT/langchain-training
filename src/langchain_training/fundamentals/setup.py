import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

provider = os.getenv("MODEL_PROVIDER", "ollama")
model_name = os.getenv("MODEL_NAME", "qwen3.5:4b")

config = {
    "temperature" : 0
}

if provider == "ollama":
    config["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    config["num_ctx"] = 4096

llm = init_chat_model(
    model = model_name,
    model_provider = provider,
    **config
)

response = llm.invoke("translate to german: it is been a while since since I did this")

print(response.content)