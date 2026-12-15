
import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"

print("ENV file exists:", env_path.exists())

load_dotenv(dotenv_path=env_path, override=True)

token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

print("Token loaded:", token is not None)
print("Token starts with hf_:", token.startswith("hf_") if token else False)
print("Token length:", len(token) if token else 0)
