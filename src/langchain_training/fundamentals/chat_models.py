from langchain_training.core.model_factory import get_model

model = get_model()

response = model.invoke("what is the capital of lichtenstein ?")

print(response.content)