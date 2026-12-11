"""FastAPI application and HTTP endpoints."""

from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.faq.service import FAQService
from app.orchestrator.schemas import OrchestratedResponse
from app.orchestrator.service import ChatOrchestrator

app = FastAPI(
    title="E-Commerce AI API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

faq_service = FAQService()
faq_service.ingest()

chat_orchestrator = ChatOrchestrator(faq_service)


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ecommerce-ai-chatbot",
    }


@app.post("/chat", response_model=OrchestratedResponse)
def chat(request: ChatRequest):
    try:
        session_id = request.session_id or str(uuid4())

        return chat_orchestrator.handle(
            session_id=session_id,
            query=request.query,
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to process request.",
        )
