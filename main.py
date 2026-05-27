from fastapi import FastAPI, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import AzureOpenAI
from pathlib import Path
from datetime import datetime

from rag_engine import search_knowledge
from langchain_engine import run_enterprise_chain

import os
import time
import uuid

# ============================================
# Load Environment Variables
# ============================================

env_path = Path('.') / '.env'
load_dotenv(dotenv_path=env_path)

# ============================================
# FastAPI App
# ============================================

app = FastAPI(
    title="Enterprise MLOps Platform",
    version="1.0.0"
)

# ============================================
# Azure OpenAI Client
# ============================================

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# ============================================
# AI Observability Store
# ============================================

ai_metrics = []

# ============================================
# Request Model
# ============================================

class AIRequest(BaseModel):
    question: str

# ============================================
# Middleware for Request Tracking
# ============================================

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):

    request_id = str(uuid.uuid4())
    start_time = time.time()

    response = await call_next(request)

    process_time = time.time() - start_time

    print(f"""
====================================
REQUEST ID: {request_id}
METHOD: {request.method}
URL: {request.url}
PROCESS TIME: {process_time:.2f} sec
====================================
""")

    response.headers["X-Process-Time"] = str(process_time)
    response.headers["X-Request-ID"] = request_id

    return response

# ============================================
# Root Endpoint
# ============================================

@app.get("/")
async def root():

    return {
        "message": "Enterprise AI Platform Running Successfully"
    }

# ============================================
# Health Check Endpoint
# ============================================

@app.get("/health")
async def health_check():

    return {
        "status": "healthy",
        "platform": "Enterprise AI Infrastructure",
        "version": "1.0.0"
    }

# ============================================
# AI Assistant
# ============================================

@app.post("/ai-assistant")
async def ai_assistant(request: AIRequest):

    start_time = time.time()

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": "You are an enterprise AI assistant."
            },
            {
                "role": "user",
                "content": request.question
            }
        ]
    )

    latency = time.time() - start_time

    return {
        "agent": "AI Assistant",
        "latency_seconds": round(latency, 2),
        "response": response.choices[0].message.content
    }

# ============================================
# Security AI
# ============================================

@app.post("/security-ai")
async def security_ai(request: AIRequest):

    start_time = time.time()

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": "You are a cybersecurity AI expert."
            },
            {
                "role": "user",
                "content": request.question
            }
        ]
    )

    latency = time.time() - start_time

    return {
        "agent": "Security AI",
        "latency_seconds": round(latency, 2),
        "response": response.choices[0].message.content
    }

# ============================================
# Cloud AI
# ============================================

@app.post("/cloud-ai")
async def cloud_ai(request: AIRequest):

    start_time = time.time()

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": "You are a cloud architecture AI expert."
            },
            {
                "role": "user",
                "content": request.question
            }
        ]
    )

    latency = time.time() - start_time

    return {
        "agent": "Cloud AI",
        "latency_seconds": round(latency, 2),
        "response": response.choices[0].message.content
    }

# ============================================
# DevOps AI
# ============================================

@app.post("/devops-ai")
async def devops_ai(request: AIRequest):

    start_time = time.time()

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": "You are a Kubernetes and DevOps expert."
            },
            {
                "role": "user",
                "content": request.question
            }
        ]
    )

    latency = time.time() - start_time

    return {
        "agent": "DevOps AI",
        "latency_seconds": round(latency, 2),
        "response": response.choices[0].message.content
    }

# ============================================
# Enterprise RAG AI
# ============================================

@app.post("/rag-ai")
async def rag_ai(request: AIRequest):

    retrieved_docs = search_knowledge(request.question)

    context = "\n".join(retrieved_docs)

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": f"""
You are an enterprise AI assistant.

Use this knowledge base:

{context}
"""
            },
            {
                "role": "user",
                "content": request.question
            }
        ]
    )

    return {
        "retrieved_knowledge": retrieved_docs,
        "response": response.choices[0].message.content
    }

# ============================================
# Async LangChain Enterprise AI
# ============================================

@app.post("/langchain-ai")
async def langchain_ai(request: AIRequest):

    request_start = time.time()

    # Retrieve semantic knowledge
    retrieved_docs = search_knowledge(request.question)

    context = "\n".join(retrieved_docs)

    # Run enterprise AI workflow
    response = run_enterprise_chain(
        question=request.question,
        context=context
    )

    latency = time.time() - request_start

    # Simulated token estimation
    estimated_tokens = (
        len(request.question.split()) +
        len(response.split())
    )

    # Simulated cost estimation
    estimated_cost = round(
        estimated_tokens * 0.00002,
        5
    )

    # Observability Metrics
    metrics = {
        "timestamp": str(datetime.utcnow()),
        "question": request.question,
        "latency_seconds": round(latency, 2),
        "estimated_tokens": estimated_tokens,
        "estimated_cost_usd": estimated_cost
    }

    ai_metrics.append(metrics)

    return {
        "retrieved_knowledge": retrieved_docs,
        "latency_seconds": round(latency, 2),
        "estimated_tokens": estimated_tokens,
        "estimated_cost_usd": estimated_cost,
        "response": response
    }

# ============================================
# AI Metrics Dashboard
# ============================================

@app.get("/ai-metrics")
async def get_ai_metrics():

    total_requests = len(ai_metrics)

    total_cost = round(
        sum(metric["estimated_cost_usd"] for metric in ai_metrics),
        5
    )

    average_latency = 0

    if total_requests > 0:

        average_latency = round(
            sum(metric["latency_seconds"] for metric in ai_metrics)
            / total_requests,
            2
        )

    return {
        "total_requests": total_requests,
        "average_latency_seconds": average_latency,
        "total_estimated_cost_usd": total_cost,
        "metrics": ai_metrics
    }

# ============================================
# Enterprise AI Gateway Router
# ============================================

@app.post("/enterprise-router")
async def enterprise_router(request: AIRequest):

    question = request.question.lower()

    # AI Routing Logic
    if "kubernetes" in question or "devops" in question:
        target_agent = "DevOps AI"

    elif "security" in question or "cybersecurity" in question:
        target_agent = "Security AI"

    elif "cloud" in question or "azure" in question:
        target_agent = "Cloud AI"

    else:
        target_agent = "General AI"

    # Retrieve Enterprise Knowledge
    retrieved_docs = search_knowledge(request.question)

    context = "\n".join(retrieved_docs)

    # Run Enterprise Workflow
    response = run_enterprise_chain(
        question=request.question,
        context=context
    )

    return {
        "selected_agent": target_agent,
        "retrieved_knowledge": retrieved_docs,
        "response": response
    }