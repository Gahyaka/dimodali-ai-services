import hmac

from fastapi import Header, HTTPException, status

from app.core.config import settings


async def verify_internal_api_key(
    x_internal_api_key: str | None = Header(default=None, alias="X-Internal-API-Key")
) -> str:
    """Verify internal API key with constant-time comparison and fail-closed guard."""
    expected_key = settings.INTERNAL_API_KEY
    if (
        not expected_key
        or not x_internal_api_key
        or not hmac.compare_digest(x_internal_api_key, expected_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "UNAUTHORIZED_ACCESS",
                "message": "Invalid or missing internal API Key header (X-Internal-API-Key)",
                "details": None,
            },
        )
    return x_internal_api_key