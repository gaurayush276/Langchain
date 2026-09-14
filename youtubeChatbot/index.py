from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel , RunnableLambda , RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGING_FACE_TOKEN")
)

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key= os.getenv("GEMINI_KEY") ,
    temperature=0.7
)

# result = model.invoke("tell me about langchain")

prompt = PromptTemplate(
    template="""you are an helpfull assistant ,
    i want you answer the {question} with the help 
    of provided context {context}
    """ ,
    input_variables= ['question' , 'context']
)

video_id = "5GPaoN-F5Ao"
def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text
try:
    ytt_api = YouTubeTranscriptApi()

    transcript_data = ytt_api.fetch(
        video_id,
        languages=["en"]
    )
    #  print(transcript_data)
    transcript = " ".join(
        snippet.text for snippet in transcript_data
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200 )
    chunks = splitter.create_documents([transcript])
    # print(transcript)
    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever(search_kwargs ={'k': 2}  )
    # result = retriever.invoke("who is commander")
    # print(result)

    question = "what is happening here and what is the hero and list the skils of him in 200 words"
    # retrieved_docs = retriever.invoke(question)
    # context_text = "\n\n".join(content.page_content for content in retrieved_docs)
    # final_prompt = prompt.invoke({ "context" : context_text , "question" : question})
    # print(final_prompt)

    # result = model.invoke(final_prompt)
    # print(result) 

    parallel_chain = RunnableParallel({
       "context" : retriever | RunnableLambda(format_docs) ,
       "question" : RunnablePassthrough() 
    })
    parser = StrOutputParser()
    # res = parallel_chain.invoke(question)
    main_chain  = parallel_chain |prompt | model | parser 
    res = main_chain.invoke(question)
    print(f"\n {res}")

except TranscriptsDisabled:
    print("No captions available for this video.")