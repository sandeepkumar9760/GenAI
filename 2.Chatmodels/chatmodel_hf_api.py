from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

model = HuggingFaceEndpoint(
    repo_id="RadixArk/Qwen4-35B-A3B-Dflash2",
    task="text-generation",
    huggingfacehub_api_token=hf_token,
)

chat = ChatHuggingFace(llm=model, verbose=True)

messages = [
    ("system", "You are a helpful translator. Translate the user sentence to French."),
    ("human", "I love programming."),
]

chat.invoke(messages)