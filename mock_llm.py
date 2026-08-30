"""
mock_llm.py
-----------
A DEMO-ONLY, rule-based stand-in for the real OpenAI call, used strictly
so this project can be run and demonstrated end-to-end WITHOUT an
OpenAI API key.

IMPORTANT:
- This module does NOT replace the real LLM integration. classifier.py
  still contains the real OpenAI call (TextClassifier._call_llm's
  "live" branch). This module is only ever used when the caller
  explicitly opts into mock mode (use_mock=True / --demo / DEMO_MODE=1).
- MockLLMProvider still returns raw text in the exact same shape a real
  LLM would (a JSON string), and it is fed through the exact same
  downstream pipeline: JSON parsing -> Pydantic schema validation ->
  category validation -> confidence validation -> retry-on-malformed.
  Nothing downstream of "get raw text from the model" is skipped or
  faked, so demo mode genuinely exercises the whole pipeline, not just
  a canned final answer.
- The classification logic here is intentionally simple keyword
  matching, NOT a real language model. It exists purely so the seven
  required categories (and the multi-issue rule) can be demonstrated
  without network access or billing.
"""

from __future__ import annotations

import re
from typing import Optional

# Exact canned responses for the seven required example messages from the
# assignment spec, plus the documented multi-issue example. These give a
# perfect, deterministic demo of all seven categories regardless of how
# the simple keyword heuristics below might behave on edge phrasing.
_CANNED_RESPONSES = {
    "my order was supposed to arrive yesterday but i still haven't received it.": ("order_issue", 0.95),
    "i don't like the product and would like to return it.": ("return_request", 0.93),
    "my credit card was charged twice for the same order.": ("payment_issue", 0.96),
    "i forgot my password and cannot login to my account.": ("account_issue", 0.97),
    "can you tell me whether this laptop has 16gb ram?": ("product_information", 0.94),
    "the product i received is completely damaged and unusable.": ("complaint", 0.95),
    "what time does your warehouse close on sundays?": ("other", 0.9),
    "order ord99881 was damaged and i was also charged twice.": ("complaint", 0.72),
}

# Keyword heuristics used as a fallback for arbitrary messages typed
# interactively in demo mode. Checked in the SAME priority order as the
# multi-issue rule documented in prompt.py / README.md, so a message
# matching several keyword groups still resolves to one category
# consistently with the documented tie-break order.
_KEYWORD_RULES: list[tuple[str, list[str]]] = [
    ("complaint", ["damaged", "broken", "unusable", "terrible", "awful", "disgusted", "furious", "poor service", "worst"]),
    ("payment_issue", ["charged", "billing", "bill", "refund", "payment", "duplicate charge", "overcharged"]),
    ("account_issue", ["password", "login", "log in", "locked out", "can't access my account", "cannot access my account"]),
    ("order_issue", ["order", "shipping", "delivery", "delayed", "missing", "arrive", "shipment", "tracking"]),
    ("return_request", ["return", "exchange", "send it back", "don't want it"]),
    ("product_information", ["specs", "specification", "compatible", "compatibility", "does it have", "available", "ram", "warranty details"]),
]


class MockLLMProvider:
    """Deterministic, offline stand-in for the real LLM call.

    Used only when the caller explicitly requests demo/mock mode. Never
    makes a network call and never requires an API key.
    """

    def generate(self, user_prompt: str) -> str:
        """Return a JSON string in the exact shape a real LLM response
        would have: {"category": "...", "confidence": ...}
        """
        import json

        message = self._extract_message(user_prompt)
        normalized = message.strip().lower()

        if normalized in _CANNED_RESPONSES:
            category, confidence = _CANNED_RESPONSES[normalized]
        else:
            category, confidence = self._classify_by_keywords(normalized)

        return json.dumps({"category": category, "confidence": confidence})

    @staticmethod
    def _extract_message(user_prompt: str) -> str:
        """Pull the raw customer message back out of the prompt text
        produced by prompt.build_user_prompt(), which wraps it in
        triple quotes.
        """
        match = re.search(r'"""\n(.*?)\n"""', user_prompt, flags=re.DOTALL)
        if match:
            return match.group(1)
        return user_prompt

    @staticmethod
    def _classify_by_keywords(normalized_message: str) -> tuple[str, float]:
        for category, keywords in _KEYWORD_RULES:
            if any(keyword in normalized_message for keyword in keywords):
                return category, 0.8
        return "other", 0.6
