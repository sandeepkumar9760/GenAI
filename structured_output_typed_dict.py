from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv     
from typing import TypedDict 

load_dotenv()  # Load environment variables from .env file
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class Review(TypedDict):
    summary: str
    sentiment : str


structured_output = model.with_structured_output(Review)

result = structured_output.invoke("The product quality is excellent, but the delivery was delayed.")

print(result)