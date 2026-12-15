from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=32)
docs = [
    "What is the capital of France?",
    "What is the capital of India?",    
    "What is the capital of Germany?"
]
result = embeddings.embed_documents(docs)

print(str(result))