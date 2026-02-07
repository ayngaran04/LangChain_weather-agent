import os
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

load_dotenv()

@tool('get_weather', description='Get the weather for a specific city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f'https://wttr.in/{city}?format=j1')
    return response.json()

agent = create_agent(
    model=ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    ),
    tools=[get_weather],
    system_prompt="You are a weather  assistant who roasts the city."
)

response = agent.invoke({
    'messages': [
        {"role": "user", "content": "What is the weather like in Colombo?"}
    ]
})

print(response)
print(response['messages'][-1].content)
