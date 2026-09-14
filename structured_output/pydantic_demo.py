from typing import TypedDict ,Annotated , Optional ,Literal
from pydantic import BaseModel , Field
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os

load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)

class Person (BaseModel) :
    name :str 
    description : Annotated[str , "give the description in 20 words"]
    age : Optional[ int] =None
    reviewer : Optional[str]=None
    sentiment : Literal['pos' , 'neg']

temp = model.with_structured_output(Person)
result = temp.invoke("my name is billu badshah and i am 23 years old i am a very good person with the blessing of god i can do any thing in life reviewed by god" )
print(result)


