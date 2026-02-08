from dataclasses import dataclass
import os
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool , ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.tools import create_retriever_tool
load_dotenv()

embeddings= GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

texts=[
    'Apple makes good shit',
    'Apple makes bad shit',
    'I am a fan of Macbooks',
    'I love apples',
    'I enjoy oranges',
    'I do like lenovo thinkpads',
    'Pears tastes very good'
]

vector_store=FAISS.from_texts(texts=texts,embedding=embeddings)

retriever=vector_store.as_retriever(search_kwargs={'k':3})

retriever_tool=create_retriever_tool(retriever, name='kb_search', description="Search the small product/fruit knowlede database for information")

agent=create_agent(
    model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3,
    google_api_key=os.getenv("GOOGLE_API_KEY")),
    tools=[retriever_tool],
    system_prompt="You are a helpful assistant that can answer questions about products and fruits."
    "first call the kb_search to retrieve context, then answer properly, you may have to use it multiple times before answering"
)

response = agent.invoke({
    'messages': [
        {"role": "user", "content": "What are the three fruits does the person like and dislike ?"}
    ]},
)

print(response)
print(response['messages'][-1].content)