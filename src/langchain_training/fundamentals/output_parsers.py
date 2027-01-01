from langchain_training.core.model_factory import get_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser


def main() -> None:

    model = get_model(
        temperature=0,
        reasoning=False
    )

    template = ChatPromptTemplate([
        ("system",
         """ You are an information assistant.

         Extract the following informations:
         intent,
         product,
         quantity
         
         Provide these informations in a valid json format.

         Use Null for missing informations.

         No explanations, no extra text.
         """),
         ("human", "{question}")
    ])

    parser = JsonOutputParser()

    chain = template | model | parser

    result = chain.invoke({"question": "I want to order 50 kg of potatoes."})

    print(result)


if __name__ == "__main__":
    main()