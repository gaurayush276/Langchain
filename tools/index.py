from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
import os 
from dotenv import load_dotenv

load_dotenv()


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key= os.getenv("GEMINI_KEY") ,
    temperature=0.7
)

@tool
def multiply(a: int, b: int) -> int:
  """Given 2 numbers a and b this tool returns their product"""
  return a * b

llm_with_tools = llm.bind_tools([multiply])

print(llm_with_tools.invoke('Hi how are you'))
print(llm_with_tools.invoke('multiply 3 with 5'))