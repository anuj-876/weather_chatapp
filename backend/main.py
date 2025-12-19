from fastapi import FastAPI
import os 
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import json
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "hello world"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        # Check if the query is weather-related
        weather_keywords = ['weather', 'temperature', 'climate', 'rain', 'sunny', 'cloudy', 'wind', 'humidity', 'forecast', 'hot', 'cold', 'celsius', 'fahrenheit', 'snow', 'storm']
        user_message = request.message.lower()
        
        is_weather_query = any(keyword in user_message for keyword in weather_keywords)
        
        if not is_weather_query:
            return {"response": "I'm a weather assistant. I can only help you with weather and climate related questions. Please ask me about the weather in any city!"}
        
        # Initialize LLM
        llm = ChatOpenAI(
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=OPENROUTER_API_KEY,
            model_name="openai/gpt-3.5-turbo",
            temperature=0.7
        )
        
        # Get the ReAct prompt template from hub
        prompt = hub.pull("hwchase17/react")
        
        # Create agent with weather tool
        agent = create_react_agent(llm, [get_weather], prompt)
        
        # Create agent executor
        agent_executor = AgentExecutor(
            agent=agent,
            tools=[get_weather],
            verbose=True,
            handle_parsing_errors=True
        )
        
        # Get response from agent
        response = agent_executor.invoke({"input": request.message})
        
        return {"response": response["output"]}
        
    except Exception as e:
        # Fallback: Try direct weather API call if city is detected
        try:
            # Extract city name from message
            words = request.message.lower().split()
            city_keywords = ['in', 'for', 'at', 'of']
            city = None
            
            for i, word in enumerate(words):
                if word in city_keywords and i + 1 < len(words):
                    city = words[i + 1].title()
                    break
            
            # If no city found, try last word as city
            if not city:
                city = words[-1].title()
            
            # Direct weather API call
            weather_response = get_weather(city)
            return {"response": weather_response}
            
        except Exception as fallback_error:
            return {"response": "Sorry, I'm having technical difficulties. Please try asking about weather in a specific city like 'Weather in Mumbai'."}


# Add this after your existing chat endpoint
@app.get("/test-llm")
def test_llm():
    """Test if OpenRouter + Langchain is working"""
    try:
        # Initialize the LLM
        llm = ChatOpenAI(
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=OPENROUTER_API_KEY,
            model_name="openai/gpt-3.5-turbo",
            temperature=0.7
        )
        
        # Simple test message
        response = llm.invoke("Say 'Hello from OpenRouter!' if you can read this.")
        
        return {
            "status": "success",
            "message": "OpenRouter connection working!",
            "llm_response": response.content
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": f"OpenRouter connection failed: {str(e)}"
        }

@tool
def get_weather(city: str) -> str:
    """Get current weather information for any city"""
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather"
        params = {
            "q": city,
            "appid": WEATHER_API_KEY,
            "units": "metric"
        }
        
        response = requests.get(url, params=params)
        data = response.json()
        
        if response.status_code == 200:
            temp = data['main']['temp']
            description = data['weather'][0]['description']
            feels_like = data['main']['feels_like']
            
            return f"Weather in {city}: {temp}°C, {description}. Feels like {feels_like}°C."
        else:
            return f"Sorry, couldn't find weather for {city}"
            
    except Exception as e:
        return f"Error getting weather: {str(e)}"