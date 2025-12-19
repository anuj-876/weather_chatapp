import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

def test_openrouter():
    try:
        # Get API key
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            print("❌ ERROR: OPENROUTER_API_KEY not found in .env file")
            return
            
        print("🔑 API Key found, testing connection...")
        
        # Initialize LLM
        llm = ChatOpenAI(
            openai_api_base="https://openrouter.ai/api/v1",
            openai_api_key=api_key,
            model_name="openai/gpt-3.5-turbo",
            temperature=0.7
        )
        
        # Test message
        response = llm.invoke("Say 'OpenRouter is working!' if you receive this.")
        
        print("✅ SUCCESS: OpenRouter connection working!")
        print(f"🤖 LLM Response: {response.content}")
        
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")

if __name__ == "__main__":
    test_openrouter()