from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
from torch import cosine_similarity

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "virat kohli is a famous cricketer from india.",
    "Ms dhoni is a former captain of the indian cricket team.",
    "Rohit sharma is a talented batsman known for his aggressive style of play.",
    "gautham gambhir is a former indian cricketer and opening batsman.",
    "Ravi shastri is a former indian cricketer and coach of the indian cricket team.",
]

query = "who is Gautham Gambhir?"

embedded_query = embeddings.embed_query(query)
embedded_documents = embeddings.embed_documents(documents)

import torch

query_tensor = torch.tensor([embedded_query], dtype=torch.float32)
documents_tensor = torch.tensor(embedded_documents, dtype=torch.float32)

scores = cosine_similarity(query_tensor, documents_tensor, dim=1)
print("Similarity scores:", sorted(scores, reverse=True))
print("Answer: ", documents[scores.argmax()])