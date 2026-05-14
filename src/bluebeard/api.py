from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from bluebeard.classifier import classify_conversation, load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Bluebeard", lifespan=lifespan)


class Message(BaseModel):
    role: str
    content: str


class ClassifyRequest(BaseModel):
    conversation: list[Message]


class ClassifyResponse(BaseModel):
    violation: bool
    confidence: float


@app.post("/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest):
    messages = [m.model_dump() for m in request.conversation]
    violation, confidence = classify_conversation(messages)
    return ClassifyResponse(violation=violation, confidence=confidence)


@app.get("/health")
async def health():
    return {"status": "ok"}
