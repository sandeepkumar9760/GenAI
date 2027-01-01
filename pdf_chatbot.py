from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate

load_dotenv()


loader = Docx2txtLoader("Supervised and unsupervised learning.docx")

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

splits = text_splitter.split_documents(documents)

embeddings  = ChatGoogleGenerativeAI(model="gemini-embedding-2-preview")

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory='my_chroma_db',
    collection_name='sample'
)

vector_store.add_documents(documents=splits)

prompt = PromptTemplate(
    template = "You are a helpful PDF assistant. Use the following context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nContext:\n{context}\n\nQuestion: {question}",
    input_variables=["context", "question"]
)



