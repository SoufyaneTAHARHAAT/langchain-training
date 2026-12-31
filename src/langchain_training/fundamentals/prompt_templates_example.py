
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import (
    BaseMessage,
    HumanMessage
)

from langchain_training.core.model_factory import get_model


def main() -> None:

    model = get_model(
        temperature=0,
        num_ctx=4096,
        reasoning=False
    )

    domain = input("Domain: ").strip()
    language = input("Language: ").strip()
    level = input("Level: ").strip()

    template = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a senior teacher specialized in {domain}.

            Answer in {language}.
            Adapt your explanations to a {level} student.
            Provide practical examples when necessary.
            """
        ),

        MessagesPlaceholder(
            variable_name="history",
            optional=True,
            n_messages=6
        ),

        ("human", "{question}")
    ])

    configured_template = template.partial(
        domain=domain,
        language=language,
        level=level
    )

    history: list[BaseMessage] = []

    print("\nAssistant configured successfully.")
    print("Commands: /history, /clear, /exit\n")

    while True:

        question = input("You: ").strip()

        if not question:
            continue

        if question == "/exit":
            print("Goodbye!")
            break

        if question == "/clear":
            history.clear()
            print("Conversation cleared.\n")
            continue

        if question == "/history":

            print("\n--- Conversation history ---")

            for message in history:
                print(
                    f"{message.type.upper()}: "
                    f"{message.content}"
                )

            print()
            continue

        # Build the messages from our template
        messages = configured_template.format_messages(
            history=history,
            question=question
        )

        # Send messages to Qwen
        response = model.invoke(messages)

        # Save the current interaction
        history.append(
            HumanMessage(content=question)
        )

        history.append(response)

        # Display the answer
        print(f"\nAI: {response.content}\n")


if __name__ == "__main__":
    main()
