import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough , RunnableLambda , RunnableParallel
load_dotenv()

def fetch_context(data) :
    context = "\n\n".join(  doc.page_content for doc in data)
    return context 

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_TOKEN")
)
video_id ="aircAruvnKk"
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key= os.getenv("GEMINI_KEY") ,
    temperature=0.7
)
prompt = PromptTemplate(
    template= "you are a helpfull assistant this is the context {context} provided and based on that answer the question {question} if there is no match of the answer then say no results found" , 
    input_variables=['context' , 'question']
)
try:
    ytt_api = YouTubeTranscriptApi()

    transcript_data = ytt_api.fetch(
        video_id,
        languages=["en"] 
    )
    # print(transcript_data)
    transcript =  "\n\n".join(  doc.text for doc in transcript_data)
    # print(transcript)
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200 )
    chunks = splitter.create_documents([transcript])
    # print(len(chunks))
    # print(chunks)
    vector_Store = FAISS.from_documents(chunks , embeddings)
    retriever = vector_Store.as_retriever ( search_kwargs = {'k':2})
    parser = StrOutputParser()

    parallel_chain = RunnableParallel({
        "context" : retriever | RunnableLambda(fetch_context), 
        "question" : RunnablePassthrough()
 } )
    main_chain = parallel_chain | prompt | model | parser 
    result = main_chain.invoke("what is taught in this video summerize in 300 words")
    print(result)

except TranscriptsDisabled:
    print("No captions available for this video.")   