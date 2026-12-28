from langchain_training.core.model_factory import get_model

from langchain_core.prompts import PromptTemplate

model = get_model()

template = PromptTemplate.from_template(
    """
    You are a helpful assistant that explains {input_technology} in {output_language}.
    Explain it in {number_of_sentences}.
    """
)

prompt = template.format(
    input_technology = "Langsmith",
    output_language = "french",
    number_of_sentences = 3
)

response = model.invoke(prompt)

print(response.content)