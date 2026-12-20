from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


prompt = PromptTemplate(
    template="Give me 5 facts about the {topic}",
    input_variables={'topic'}

)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'Career skills needed for next 10 years'})

print(result)

