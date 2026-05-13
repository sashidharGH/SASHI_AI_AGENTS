import os
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage

# Providers
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Load environment variables
from dotenv import load_dotenv
from pathlib import Path

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# Read variables
provider = os.getenv("LLM_PROVIDER")
api_key = os.getenv("LLM_API_KEY")
model_name = os.getenv("LLM_MODEL")

# Initialize dynamically
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

print("Provider:", provider)
print("Model:", model_name)
print("API Key:", api_key[:10] if api_key else "NOT FOUND")
print(type(api_key))

llm_providers = {
    "openai": lambda: ChatOpenAI(
        openai_api_key=api_key,
        model=model_name,
        temperature=0.7
    ),

    "groq": lambda: ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.7
    )
}

if provider not in llm_providers:
    raise ValueError(f"Unsupported provider: {provider}")

llm = llm_providers[provider]()

# User input
user_input = input("Enter your prompt: ")

# Invoke model
response = llm.invoke([
    HumanMessage(content=user_input)
])

# Print output
print("\n===== AI RESPONSE =====\n")
print(response.content)