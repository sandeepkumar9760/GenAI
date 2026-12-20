from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt = PromptTemplate(
    template="give me detailed facts about the {topic}",
    input_variables=['topic']
)
prompt2 = PromptTemplate(
    template="give me just the most important facts or summary of the {report} in 2 lines.",
    input_variables=['report']
)

parser = StrOutputParser()


chain = prompt | model | parser | prompt2 | model | parser 

result = chain.invoke({'topic':'future of AI in 2027'})

print(result)