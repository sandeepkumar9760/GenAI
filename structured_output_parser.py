from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_classic.output_parsers import StructuredOutputParser , ResponseSchema
from langchain_core.prompts import PromptTemplate



load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

schema = [
    ResponseSchema(name='fact-1' , description='Give fact no 1 for the topic.'),
    ResponseSchema(name='fact-2' , description='Give fact no 2 for the topic.'),
    ResponseSchema(name='fact-3' , description='Give fact no 3 for the topic.'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = "give me facts about the {topic} \n {format_instructions}",
    input_variables=['topic'],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({'topic':'Raj shamami'})
print(result)