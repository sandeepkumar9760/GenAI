from langchain_community.vectorstores import FAISS  
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()

embd = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


all_docs = [
    # Relevant health and fitness documents
    Document(
        page_content="Regular walking improves cardiovascular health and reduces stress.",
        metadata={"source": "H1"}
    ),
    Document(
        page_content="Protein-rich foods support muscle growth and recovery after resistance training.",
        metadata={"source": "H2"}
    ),
    Document(
        page_content="Getting 7 to 9 hours of sleep helps muscle recovery and improves mental health.",
        metadata={"source": "H3"}
    ),
    Document(
        page_content="Mindfulness and meditation help reduce stress and improve concentration.",
        metadata={"source": "H4"}
    ),
    Document(
        page_content="Drinking sufficient water throughout the day helps maintain hydration and physical performance.",
        metadata={"source": "H5"}
    ),
    Document(
        page_content="Strength training increases muscle mass, improves bone density and supports metabolism.",
        metadata={"source": "H6"}
    ),
    Document(
        page_content="A balanced diet containing carbohydrates, proteins and healthy fats supports overall health.",
        metadata={"source": "H7"}
    ),
    Document(
        page_content="Progressive overload involves gradually increasing exercise demands to stimulate muscle growth.",
        metadata={"source": "H8"}
    ),
    Document(
        page_content="Creatine supplementation can improve strength and high-intensity exercise performance.",
        metadata={"source": "H9"}
    ),
    Document(
        page_content="Cardiovascular exercises such as running and cycling improve heart and lung function.",
        metadata={"source": "H10"}
    ),

    # Partially relevant documents
    Document(
        page_content="Smartwatches use sensors to monitor heart rate, daily steps and sleep patterns.",
        metadata={"source": "P1"}
    ),
    Document(
        page_content="Machine learning models can predict health risks using historical patient data.",
        metadata={"source": "P2"}
    ),
    Document(
        page_content="Fitness applications use recommendation algorithms to generate personalized workout plans.",
        metadata={"source": "P3"}
    ),
    Document(
        page_content="Electric bicycles provide motor-assisted transportation while allowing physical activity.",
        metadata={"source": "P4"}
    ),
    Document(
        page_content="Solar energy systems convert sunlight into electricity to meet household energy requirements.",
        metadata={"source": "P5"}
    ),

    # Irrelevant documents
    Document(
        page_content="Python is a popular programming language used for backend development and artificial intelligence.",
        metadata={"source": "I1"}
    ),
    Document(
        page_content="Black holes possess extremely strong gravitational fields that prevent light from escaping.",
        metadata={"source": "I2"}
    ),
    Document(
        page_content="The FIFA World Cup 2022 was hosted by Qatar and won by Argentina.",
        metadata={"source": "I3"}
    ),
    Document(
        page_content="PostgreSQL is a relational database management system supporting complex SQL queries.",
        metadata={"source": "I4"}
    ),
    Document(
        page_content="Docker containers package applications and their dependencies into portable environments.",
        metadata={"source": "I5"}
    )
]
# CREATED FAISS VECTORE STORE
vector_store = FAISS.from_documents(documents=all_docs , embedding=embd)


# CREATED RETRIEVERS

similarity_retiriever = vector_store.as_retriever(search_type="similarity" , search_kwargs={"k":5})

multi_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k":5}),
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
)

query = "how can i improve my fitness and health"

similarity_res = similarity_retiriever.invoke(query)

multiret_res = multi_retriever.invoke(query)
print("*"*10,"Result of Similarity search" , "*"*10)
for i, doc in enumerate(similarity_res, start=1):
    print(f"--- Result {i} ---")
    print("Content:", doc.page_content)
    print()

print("*"*100)
print("*"*10 , "Result of MultiQueryRetriever" , "*"*10)
for i,doc in enumerate(multiret_res , start=1):
    print(f"--- Result {i} ---")
    print("Content: ", doc.page_content)
    print()