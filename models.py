"""
models.py
---------
Pydantic schema definitions used to validate the structured output
returned by the LLM. This is the single source of truth for what a
"valid" classification result looks like.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    """The seven allowed classification categories.

    Using a str Enum means Pydantic will reject ANY value that is not
    exactly one of these strings, which is what gives us hard
    "category validation" (requirement #8) for free.
    """

    ORDER_ISSUE = "order_issue"
    RETURN_REQUEST = "return_request"
    PAYMENT_ISSUE = "payment_issue"
    ACCOUNT_ISSUE = "account_issue"
    PRODUCT_INFORMATION = "product_information"
    COMPLAINT = "complaint"
    OTHER = "other"


class ClassificationResult(BaseModel):
    """The final, validated output of the classifier.

    category   -- one of the seven Category values (required)
    confidence -- float in [0.0, 1.0] (required)
    reason     -- optional short explanation, never required by callers
    """

    category: Category
    confidence: float = Field(...)
    reason: Optional[str] = None

    @field_validator("confidence")
    @classmethod
    def confidence_must_be_in_range(cls, value: float) -> float:
        # Belt-and-suspenders: Field(ge=..., le=...) would also work, but
        # a custom validator lets us raise a clearer, project-specific
        # error message that is easy to unit test.
        if value < 0.0 or value > 1.0:
            raise ValueError(
                f"confidence must be between 0.0 and 1.0, got {value}"
            )
        return value

    def to_output_dict(self) -> dict:
        """Return only the fields the assignment requires in the final
        output, dropping `reason` when it wasn't provided so the
        successful output matches the spec exactly:
        {"category": "...", "confidence": 0.95}
        """
        data = {"category": self.category.value, "confidence": self.confidence}
        if self.reason:
            data["reason"] = self.reason
        return data


class ClassificationError(BaseModel):
    """Returned instead of a ClassificationResult when the classifier
    could not produce a valid result (e.g. LLM failure, malformed JSON
    after retry, empty input, etc.). Keeping this as its own schema
    means callers can always check for an "error" key rather than
    catching exceptions when they don't want to.
    """

    error: str
    detail: Optional[str] = None
