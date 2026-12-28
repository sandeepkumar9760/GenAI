from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_core.documents import Document
load_dotenv()

emb = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

docs1 = Document(
    page_content="Virat Kohli is one of the highest run-scorers in international cricket and T20 leagues, known for his consistency and chasing ability.",
    metadata={"ipl_team": "Royal Challengers Bengaluru"}
)

docs2 = Document(
    page_content="MS Dhoni is a legendary wicketkeeper-batter and captain, famous for his calm demeanor, finishing skills, and leading his franchise to five titles.",
    metadata={"ipl_team": "Chennai Super Kings"}
)

docs3 = Document(
    page_content="Jasprit Bumrah is a premier right-arm fast bowler renowned for his unorthodox action, deadly yorkers, and economy rate in the death overs.",
    metadata={"ipl_team": "Mumbai Indians"}
)

docs4 = Document(
    page_content="Rohit Sharma is an explosive opening batter and successful captain, holding the record for the highest individual score in ODI cricket.",
    metadata={"ipl_team": "Mumbai Indians"}
)

docs5 = Document(
    page_content="Hardik Pandya is a dynamic pace-bowling all-rounder who contributes with both power-hitting in the middle order and crucial breakthroughs with the ball.",
    metadata={"ipl_team": "Mumbai Indians"}
)

docs = [docs1, docs2, docs3, docs4, docs5]

vector_store = Chroma(
    embedding_function=emb,
    persist_directory='my_chroma_db',
    collection_name='sample'
)

vector_store.add_documents(documents=docs)

result = vector_store.similarity_search(
    query="who among these is all rounder bowler?",
    k=1
)

print(result)


updated_doc1 = Document(
    page_content="Virat Kohli is the former captain of RCB and he is very discipline towards his goals and habits.",
    metadata={"ipl_team": "Royal Challengers Bengaluru"}
)



vector_store.update_document(document_id='b2c3334d-a402-4371-9eb4-5e3e4243f173', document=updated_doc1)

print(vector_store.get(include=['embeddings' , 'documents' , 'metadatas']))

