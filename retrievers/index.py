from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv 
import os 
load_dotenv()

HUGGING_FACE_TOKEN = os.getenv('HUGGING_FACE_TOKEN') 

embeddingModel = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=HUGGING_FACE_TOKEN
)

documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
    Document(page_content="Chroma bhut haramzada h ."),
    Document(page_content="haramzada hona buri baat nhi h ."),
]


vectorstore = Chroma.from_documents(
    documents= documents , 
    embedding = embeddingModel , 
    collection_name = "my_collection",
    persist_directory="./chroma_db"
)
retriever = vectorstore.as_retriever (search_kwargs = { 'k' : 3 })
# MMR = Maximal Marginal Relevance  (demo)
retriever = vectorstore.as_retriever ( search_type = "mmr" , search_kwargs = { 'k' : 3 , "lambda_mul" : 0.5})
query = "What is chroma used for"
result = retriever.invoke(query)

for i , doc in enumerate (result) :
    print(f"\n-- Result {i+1}--")
    print(doc.page_content)