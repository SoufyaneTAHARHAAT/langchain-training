from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from langchain_training.core.model_factory import get_model

model = get_model()

messages = [
    SystemMessage(content="You are a helpful assistant."),
]

messages.append(HumanMessage(content="My name is Soufyane."))

response = model.invoke(messages)

print("AI: ",response.content)

messages.append(response)

# doesnt know the name
# response = model.invoke("What is my name ?")

messages.append(HumanMessage(content="What is my name ?"))

response = model.invoke(messages)
print(response.content)
messages.append(response)

# Display the whole conversation
for message in messages:
    print(f"{message.type}: {message.content}")


