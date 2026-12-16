from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_output_tokens=300, temperature=0.5)
llm = model
chat_history =[
    SystemMessage(content="You are a helpful assistant."),
]
while True:
    user_input = input("User: ")
    if(user_input=="exit"):
        print("I hope i helped you with good assistance! " \
        "Thank you for having a chat with me")
        break
    chat_history.append(HumanMessage(content=user_input))
    response = llm.invoke(chat_history)
    print("AI:" , response.text)
    chat_history.append(AIMessage(content=response.text))

    