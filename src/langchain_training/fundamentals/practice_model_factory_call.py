
from time import perf_counter
from pprint import pprint

from langchain_training.core.model_factory import get_model


def main() -> None:

    model = get_model()

    print("LLM Inspector")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        # Start measuring execution time
        start = perf_counter()

        # Invoke the model
        response = model.invoke(question)

        # End measuring execution time
        end = perf_counter()

        duration = end - start

        # Extract token usage
        usage = response.usage_metadata or {}

        # Display the generated response
        print(f"\nAI: {response.content}")

        # Display statistics
        print("\n--- Execution statistics ---")

        print(
            f"Response type: {type(response).__name__}"
        )

        print(
            f"Input tokens: {usage.get('input_tokens', 'N/A')}"
        )

        print(
            f"Output tokens: {usage.get('output_tokens', 'N/A')}"
        )

        print(
            f"Total tokens: {usage.get('total_tokens', 'N/A')}"
        )

        print(f"Duration: {duration:.2f} seconds")

        # Display provider-specific metadata
        print("\n--- Response metadata ---")

        pprint(response.response_metadata)

        print()


if __name__ == "__main__":
    main()
