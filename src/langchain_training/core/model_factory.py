import os

from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import (BaseChatModel)

load_dotenv()

def get_model(provider: str | None = None,
              model_name: str | None = None,
              temperature: float = 0.0,
              **kwargs: any) -> BaseChatModel:
    
    provider = provider or os.getenv("MODEL_PROVIDER", "ollama")

    model_name = model_name or os.getenv("MODEL_NAME", "qwen3.5:4b")

    config = {
        "temperature" : temperature
    }

    if provider == "ollama":
        config["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        config["num_ctx"] = 4096

    config.update(kwargs)

    return init_chat_model(
        model = model_name,
        model_provider = provider,
        **config
    )