from fastapi import APIRouter, Depends, HTTPException, status
from app.core.security import verify_internal_api_key
from app.schemas.chat_schema import (
    IntentClassifyData,
    IntentClassifyRequest,
    StandardResponse,
)
from app.services.intent_service import intent_service

router = APIRouter()


def ensure_intent_model_ready() -> None:
    """Raise HTTP 503 when local intent classification artifacts are not loaded."""
    if not intent_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "INTENT_MODEL_NOT_READY",
                "message": "Intent classification model artifacts are not loaded yet.",
            },
        )


@router.post(
    "/intent/classify",
    response_model=StandardResponse[IntentClassifyData],
    dependencies=[Depends(verify_internal_api_key)],
    tags=["Intent Classification"],
)
async def classify_intent(payload: IntentClassifyRequest):
    ensure_intent_model_ready()
    intent, confidence, probabilities = intent_service.predict(payload.text)
    return StandardResponse(
        status_code=200,
        message="Intent classified successfully",
        data=IntentClassifyData(
            intent=intent,
            confidence=confidence,
            probabilities=probabilities,
        ),
    )