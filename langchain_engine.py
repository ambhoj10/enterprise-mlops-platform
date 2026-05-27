from langchain_core.prompts import PromptTemplate
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
from pathlib import Path
import os

# ==============================
# Load Environment Variables
# ==============================

env_path = Path('.') / '.env'
load_dotenv(dotenv_path=env_path)

# ==============================
# Azure OpenAI LLM
# ==============================

llm = AzureChatOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    temperature=0.3
)

# ==============================
# Enterprise Prompt Template
# ==============================

enterprise_prompt = PromptTemplate(
    input_variables=["question", "context"],
    template="""
You are an Enterprise AI Architect.

Use the following enterprise knowledge:

{context}

User Question:
{question}

Provide a detailed enterprise-grade response.
"""
)

# ==============================
# LangChain Pipeline
# ==============================

chain = enterprise_prompt | llm

# ==============================
# Enterprise Workflow Function
# ==============================

def run_enterprise_chain(question, context):

    response = chain.invoke({
        "question": question,
        "context": context
    })

    return response.content