from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from langchain_core.tools import tool

from langchain_training.core.model_factory import get_model


model = get_model()


@tool
def get_stock(product_name: str) -> int:
    """Return the available stock of a product."""

    return 150


model_with_tools = model.bind_tools([get_stock])


messages = [
    SystemMessage(
        content="You are a stock management assistant. "
                "Always use the stock tool for stock questions."
    ),
    HumanMessage(
        content="What is the stock of Coca-Cola?"
    )
]


# First LLM call
response = model_with_tools.invoke(messages)

messages.append(response)

print("CONTENT: ")
print(response.content)
print("\nTOOL CALLS: ")
print(response.tool_calls)


# Execute requested tools
# for tool_call in response.tool_calls:

#     if tool_call["name"] == "get_stock":

#         result = get_stock.invoke(
#             tool_call["args"]
#         )

#         tool_message = ToolMessage(
#             content=str(result),
#             tool_call_id=tool_call["id"],
#             name=tool_call["name"]
#         )

#         messages.append(tool_message)


# # Second LLM call, if an available tool was requested
# if response.tool_calls:
#     final_response = model.invoke(messages)

#     messages.append(final_response)

#     print(final_response.content)

# else:
#     print(response.content)