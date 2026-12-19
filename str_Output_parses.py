from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

template1 = PromptTemplate(
    template="write a shot summary on the {topic} in less than 100 words.", input_variables=["topic"]
)

template2 = PromptTemplate(
    template= "write a short note on the {text} in less than 100 words.", input_variables=["text"]
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': 'LLms'})

print(result)
