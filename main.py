
from dataclasses import dataclass


import os
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool , ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.vectorstores import FAISS
load_dotenv()








@dataclass
class Context:
    user_id: str


@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    temperature_fahrenheit: float
    humidity: float


@tool('locate_user', description='Look up users city based on the context')
def locate_user(runtime:ToolRuntime[Context]):
    match runtime.context.user_id:
        case "user1":
            return "Colombo"
        case "user2":
            return "Delhi"
        case _:
            return "Unknown"


@tool('get_weather', description='Get the weather for a specific city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f'https://wttr.in/{city}?format=j1')
    return response.json()


model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0.3,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


checkpointer = InMemorySaver()


agent = create_agent(
    model=model,
    tools=[locate_user,get_weather],
    system_prompt="You are a weather  assistant who roasts the city.",
    context_schema= Context,
    response_format= ResponseFormat,
    checkpointer=checkpointer
) 


config = {'configurable': {'thread_id': '1'}}


response = agent.invoke({
    'messages': [
        {"role": "user", "content": "What is the weather like ?"}
    ]},
    config=config,
    context=Context(user_id="user1")
)


print(response['structured_response'])
print(response['structured_response'].summary)
print(response['structured_response'].temperature_celsius)
