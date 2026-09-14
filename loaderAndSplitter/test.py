
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel
from langchain_community.document_loaders import PyPDFLoader
import os
load_dotenv()


GEMINI_KEY = os.getenv("GEMINI_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)
loader = PyPDFLoader('loaderAndSplitter/Ayush_genai.pdf')

docs = loader.load()

parser = StrOutputParser()
prompt = PromptTemplate( 
    template= "give the skills of the {topic} " , 
    input_variables= ['topic']
)

prompt1 = PromptTemplate( 
    template= "what role the developer should be assigned having {topic} " , 
    input_variables= ['topic']
)
prompt2 = PromptTemplate(
    template= "give 5 project that the developer is capable of having {topic}" ,
    input_variables=['topic']
)

skills = RunnableParallel({
    'skills' :  RunnableSequence(prompt , model , parser) ,
    'role' : RunnableSequence(prompt1 , model , parser)
      })
chain = RunnableSequence(prompt2 , model , parser )

print(chain.invoke({"topic" :docs }))

