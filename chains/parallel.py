from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import os
load_dotenv()


GEMINI_KEY = os.getenv("GEMINI_KEY")
parser = StrOutputParser()
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)
model1 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=GEMINI_KEY,
    temperature=0.7
)
prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes', 'quiz']
)


parallel_chain = RunnableParallel({
    'notes' : prompt1 | model | parser , 
    'quiz' : prompt2 | model1 | parser 
})

merge_chain = prompt3 | model | parser 

chain = parallel_chain | merge_chain 
text = """
The ocean is one of the most remarkable and mysterious parts of our planet. It covers more than seventy percent of Earth’s surface and plays an important role in supporting life. Although humans have explored only a small portion of the ocean, scientists continue to discover new species, underwater landscapes, and fascinating natural processes.

The ocean is home to an enormous variety of living organisms. Tiny plankton float near the surface, while enormous whales travel through deep waters. Coral reefs provide shelter for thousands of species, including colorful fish, sea turtles, and many types of marine plants. Even in the darkest parts of the ocean, where sunlight cannot reach, strange and highly adapted creatures survive.

Oceans also have a major influence on Earth's climate. They absorb large amounts of heat from the atmosphere and help distribute that heat around the planet through ocean currents. They also participate in the water cycle through evaporation, which eventually contributes to clouds and rainfall. Without healthy oceans, weather patterns and temperatures around the world could change significantly.

However, oceans face serious threats. Plastic pollution, oil spills, overfishing, and rising temperatures are damaging marine ecosystems. Coral bleaching, for example, can occur when unusually warm water stresses coral reefs. Plastic waste can also be mistaken for food by marine animals, causing injury or death.

Protecting the ocean is therefore important for both marine life and humans. Reducing plastic consumption, preventing pollution, using marine resources responsibly, and supporting conservation efforts can help protect these ecosystems.

The ocean is not simply a vast body of water. It is a complex world filled with life, energy, and unexplored mysteries. Understanding and protecting it is essential for the future of our planet.
"""

result = chain.invoke({'text':text})

print(result)

# chain.get_graph().print_ascii()
