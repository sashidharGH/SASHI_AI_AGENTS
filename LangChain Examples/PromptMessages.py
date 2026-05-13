import os
from pathlib import Path
from dotenv import load_dotenv

from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate

# LOAD ENV VARIABLES
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

provider = os.getenv("LLM_PROVIDER")
api_key = os.getenv("LLM_API_KEY")
model_name = os.getenv("LLM_MODEL")

print("Provider:", provider)
print("Model:", model_name)
print("API Key:", api_key[:10] if api_key else "NOT FOUND")

# PYDANTIC MODEL
class AIResponse(BaseModel):
    context: str
    conclusion: str

# INITIALIZE LLM
llm_providers = {

    "openai": lambda: ChatOpenAI(
        api_key=api_key,
        model=model_name,
        temperature=0.7
    ),

    "groq": lambda: ChatGroq(
        api_key=api_key,
        model_name=model_name,
        temperature=0.7
    )
}

if provider not in llm_providers:
    raise ValueError(f"Unsupported provider: {provider}")

llm = llm_providers[provider]()

# STRUCTURED OUTPUT
structured_llm = llm.with_structured_output(AIResponse)

# USER INPUTS
role = input("What should be the role of AI: ")
tone = input("What should be the tone?: ")
user_input = input("What would you like to ask?: ")

# CHAT PROMPT TEMPLATE
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Role:
        {role}

        Tone:
        {tone}

        Instructions:
        - Give accurate answers
        - Keep response well structured
        - Explain concepts clearly
        - Return output strictly in structured format      """
    ),

    (
        "human",
        """
        User Question:
        {user_input}
        """
    )
])

# CREATE FINAL PROMPT
final_prompt = prompt_template.invoke({

    "role": role,
    "tone": tone,
    "user_input": user_input
})

# EXECUTE LLM
response = structured_llm.invoke(final_prompt)

# OUTPUT
print("\n===== FINAL PROMPT =====\n")
print(final_prompt)

print("\n===== STRUCTURED AI RESPONSE =====\n")

print("Context:")
print(response.context)

print("\nConclusion:")
print(response.conclusion)