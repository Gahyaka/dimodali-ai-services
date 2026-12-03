from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import verify_internal_api_key
from app.schemas.chat_schema import (
    SentimentClassifyData,
    SentimentClassifyRequest,
    StandardResponse,
)
from app.services.sentiment_service import sentiment_service

router = APIRouter()


@router.post(
    "/sentiment/classify",
    response_model=StandardResponse[SentimentClassifyData],
    dependencies=[Depends(verify_internal_api_key)],
    tags=["Sentiment Analysis"],
)
async def classify_sentiment(payload: SentimentClassifyRequest):
    """Classify customer review sentiment into 'positif' or 'negatif'."""
    if not sentiment_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "SENTIMENT_MODEL_NOT_READY",
                "message": "Sentiment analysis model artifacts are not loaded yet.",
            },
        )

    sentiment, confidence, probabilities = sentiment_service.predict(payload.text)
    return StandardResponse(
        status_code=200,
        message="Sentiment classified successfully",
        data=SentimentClassifyData(
            sentiment=sentiment,
            confidence=round(confidence, 4),
            probabilities=probabilities,
        ),
    )
