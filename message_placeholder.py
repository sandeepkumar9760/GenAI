from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder

chat_template = ChatPromptTemplate([
    ('system', "You are a customer support agent for a Company."),
    MessagesPlaceholder(variable_name="chat_history"),
    ('human', "{query}"),
])

chat_history = []

with open("queries.txt") as file:
    chat_history = [("human", line.strip()) for line in file if line.strip()]

chat_template.invoke({"chat_history": chat_history, "query": "Where is my refund?"})
print("Chat History:", chat_history)