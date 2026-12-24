import json

from pathlib import Path

from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)

from langchain_training.core.model_factory import get_model


SYSTEM_PROMPT = """
You are a senior software engineer and teacher.

Your responsibilities:
- Explain programming concepts.
- Help users learn Python and AI engineering.
- Provide practical examples when necessary.
- Adapt your explanations to beginners.
"""

CONVERSATION_FILE = Path("conversation.json")


def display_history(messages: list[BaseMessage]) -> None:

    print("\n--- Conversation history ---")

    for message in messages:

        if isinstance(message, SystemMessage):
            continue

        print(
            f"{message.type.upper()}: {message.content}"
        )

    print()

def save_conversation(
        messages: list[BaseMessage]
) -> None:
    with CONVERSATION_FILE.open(
        "w",
        encoding= "utf-8",
    ) as file:
        json.dump(
            messages_to_dict(messages),
            file,
            ensure_ascii=False,
            indent=4
        )
    print("Conversation saved.")

def load_conversation() -> list[BaseMessage]:

    if not CONVERSATION_FILE.exists():
        print("No conversation file found.")
        return None
    with CONVERSATION_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)
        print("Conversation loaded.")
        return messages_from_dict(data)

def main() -> None:

    model = get_model()

    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("Python Learning Assistant")
    print("Commands: /history, /clear, /exit\n")

    while True:

        question = input("You: ").strip()

        if not question:
            continue

        if question == "/save":
            save_conversation(messages)
            continue

        if question == "/load":
            loaded_messages = load_conversation()

            if loaded_messages:
                messages = loaded_messages

            continue

        if question == "/exit":

            print("Goodbye!")
            break

        if question == "/history":

            display_history(messages)
            continue

        if question == "/clear":

            messages = [
                SystemMessage(content=SYSTEM_PROMPT)
            ]

            print("Conversation cleared.\n")
            continue

        human_message = HumanMessage(
            content=question
        )

        messages.append(human_message)

        response = model.invoke(messages)

        messages.append(response)

        print(f"\nAI: {response.content}\n")


if __name__ == "__main__":
    main()
