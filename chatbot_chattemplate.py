from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_output_tokens=300, temperature=0.5)

chat_template = ChatPromptTemplate.from_messages([
    ('system', "You are a helpful assistant that specializes in {domain}."),
    ('human', "Please make me a plan for learning {domain} in the next {timeframe}."),
])
prompt = chat_template.invoke({"domain": "Python programming", "timeframe": "30 days"})

print("Prompt:", prompt)