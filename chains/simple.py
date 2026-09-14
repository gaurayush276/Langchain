from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)
prompt = PromptTemplate( 
    template="give 5 lines of the {topic}" ,
    input_variables=['topic']
)

parser = StrOutputParser() 

chain = prompt | model | parser
result = chain.invoke({ "topic": "LLM"})
print(result)