from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser , PydanticOutputParser
from pydantic import BaseModel , Field 
from typing import Literal
from langchain_core.runnables import RunnableBranch , RunnableLambda
from langchain_core.prompts import PromptTemplate


load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser = StrOutputParser()

class feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description="Give me the sentiment of the provided feedback")

parser2 = PydanticOutputParser(pydantic_object=feedback)

prompt1 = PromptTemplate(
    template="Classify the following feedback into positive or negative sentiment {feedback} \n , {format_instructions}",
    input_variables=['feedback'],
    partial_variables={'format_instructions':parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template="you are customer executive and Write a appropriate response to the positive feedback, choose best response \n {feedback}",
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template = "you are customer executive and Write a appropriate response to the negative feedback, choose best response\n {feedback}",
    input_variables=['feedback']
)



branch_chain = RunnableBranch(
    (lambda x : x.sentiment=='positive' , prompt2 | model | parser),
    (lambda x : x.sentiment =='negative' , prompt3 | model | parser),
    RunnableLambda(lambda x : "could not find the sentiment")

)

chain = classifier_chain | branch_chain
print(chain.invoke({'feedback': 'This product is terrible'}))

print(chain.get_graph().print_ascii())