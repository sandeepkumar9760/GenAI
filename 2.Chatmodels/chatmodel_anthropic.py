from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

model = ChatAnthropic(model_name="claude-v1")

result = model.invoke("what is the capital of india?")

print(result.content)