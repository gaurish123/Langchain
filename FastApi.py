from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from fastapi import FastAPI
import os
from langserve import add_routes
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(model="groq/compound-mini")

genericMessage = "Convert text from english to {language}:"

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", genericMessage), ("user","{text}")
    ]
)
outputParser = StrOutputParser()
chain = prompt|llm|outputParser

#App Defination
app = FastAPI(title = "langchain Server",
              version = "1.0",
              description  = "A simple API demo using langchain")

add_routes(
    app,
    chain,
    path = "/chain"
)

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)