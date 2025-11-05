from typing import Optional
from pydantic import BaseModel, Field
from datetime import datetime

from voyager.state.enums import  ErrorType


class ErrorDetail(BaseModel):
    error_type: ErrorType
    message: str
    suggestion: Optional[str] = None


class ErrorResponse(BaseModel):
    """Standardized error response schema."""
    status: str = "error"
    request_id: str
    question: Optional[str] = None
    error: ErrorDetail
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

class ResponseData(BaseModel):
    """Structured data for the final response."""
    final_answer: Optional[str] = None
    confidence: Optional[float] = None

class SuccessResponse(BaseModel):
    """Final success response with merged data from all hops."""
    status: str = "success"
    request_id: str
    question: Optional[str] = None
    data: ResponseData = Field(default_factory=ResponseData)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
