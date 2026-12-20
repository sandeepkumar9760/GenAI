from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel , Field
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class person(BaseModel):
    name : str = Field(description="Name of the person.")
    age : int =Field(lt=50 , gt=18, description="Age of the person.")
    city : str = Field(description="city of the person he or she belongs to.")
    facts: list[str] = Field(description="Give me 4 facts about the person that motivate sthe reader.")


parser = PydanticOutputParser(pydantic_object=person)

template = PromptTemplate(
    template="Give me name , age and city the {person}\n , {format_instructions}",
    input_variables={'person'},
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({'person':'Raj shamami'})

print(result)