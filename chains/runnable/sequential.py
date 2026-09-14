from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
import os
load_dotenv()


GEMINI_KEY = os.getenv("GEMINI_KEY")
parser = StrOutputParser()
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)

prompt1 = PromptTemplate( 
    template= "generate a short story about {topic}",
    input_variables=['topic']
)

prompt1 = PromptTemplate( 
    template= "give the main character of the {topic}",
    input_variables=['topic']
)

chain = RunnableSequence(prompt1 ,model , parser , prompt1 , model , parser )
result = chain.invoke({'topic' : 'merchant of venice'}) 
print(result)