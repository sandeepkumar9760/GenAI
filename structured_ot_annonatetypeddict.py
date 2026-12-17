from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict , Optional , Literal , Annotated

load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class Review(TypedDict):
    key_themes : Annotated[list[str], "A list of key themes or topics mentioned in the review."]
    summary : Annotated[str , "A brief summary of the review."]
    sentiment : Annotated[Literal["positive", "negative", "neutral"], "The sentiment of the review."]
    name : Annotated[Optional[str], "The name of the reviewer, if available."]
    rating : Annotated[Optional[int], "The rating given by the reviewer, if available."]
    pros : Annotated[Optional[list[str]], "A list of positive aspects mentioned in the review, if available."]
    cons : Annotated[Optional[list[str]], "A list of negative aspects mentioned in the review, if available."]

structured_output = model.with_structured_output(Review)

result = structured_output.invoke("*** Reviewer Name:  Rahul Sharma  Product: Electric Room Heater  Rating: 4.5/5 ⭐I recently purchased this electric room heater, and I am quite happy with its overall performance. It heats the room quickly and provides good warmth, especially during cold winter mornings. The design is compact and lightweight, making it easy to move from one room to another. I also like that it operates quietly and is very simple to use. However, I noticed that it consumes quite a bit of electricity when used for long hours, and it may not be suitable for larger rooms. The outer body also gets hot during operation, so a little extra care is needed. Overall, it is a good-quality product that offers decent value for money, and I would recommend it to anyone looking for a heater for everyday home use.""")

print(result['pros'])
print(result['cons'])
