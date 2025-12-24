import os
from fastapi import HTTPException, Security, Depends
from fastapi.security import APIKeyHeader
from starlette.status import HTTP_403_FORBIDDEN

# API key header field
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Token validation logic
async def get_api_key(api_key_header: str = Security(API_KEY_HEADER)):
    """
    Validate API key from request header against configured value.
    """
    if not api_key_header:
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN, detail="API key is missing"
        )

    # Get the configured API key from environment variable
    valid_api_key = os.getenv("API_KEY")

    if not valid_api_key:
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN, 
            detail="API key authentication is not properly configured"
        )

    if api_key_header != valid_api_key:
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN, detail="Invalid API key"
        )

    return api_key_header
