from fastapi import APIRouter
from app.api.v1.endpoints import chat, health, intent, sentiment

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(intent.router)
api_router.include_router(chat.router)
api_router.include_router(sentiment.router)