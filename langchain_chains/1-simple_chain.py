from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from pathlib import Path

load_dotenv(Path(__file__).parent.parent / ".env", override=True)

prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

model = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_CHAT_MODEL_NAME", "gemini-3.5-flash"),
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.9,
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'cricket'})

print(result)

chain.get_graph().print_ascii()
