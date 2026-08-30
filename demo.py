"""
demo.py
-------
Standalone, non-interactive script that demonstrates the COMPLETE
input -> classification -> JSON output pipeline for all seven required
categories (plus the multi-issue example), using MOCK/DEMO mode.

Run this with:
    python demo.py

No OpenAI API key is required. This script sets use_mock=True
explicitly on TextClassifier, so it never attempts a real API call.
It exercises the exact same pipeline as live mode (input validation ->
prompt construction -> "LLM" call -> JSON parsing -> Pydantic schema
validation -> category validation -> confidence validation), just with
MockLLMProvider standing in for the real OpenAI call.
"""

import json

from classifier import TextClassifier

DEMO_MESSAGES = [
    ("My order was supposed to arrive yesterday but I still haven't received it.", "order_issue"),
    ("I don't like the product and would like to return it.", "return_request"),
    ("My credit card was charged twice for the same order.", "payment_issue"),
    ("I forgot my password and cannot login to my account.", "account_issue"),
    ("Can you tell me whether this laptop has 16GB RAM?", "product_information"),
    ("The product I received is completely damaged and unusable.", "complaint"),
    ("What time does your warehouse close on Sundays?", "other"),
    ("Order ORD99881 was damaged and I was also charged twice.", "complaint (multi-issue example)"),
]


def main() -> None:
    print("=" * 70)
    print("Prompt-Based Text Classifier -- OFFLINE DEMO MODE")
    print("No OpenAI API key required. Uses MockLLMProvider, not a real LLM.")
    print("=" * 70)
    print()

    clf = TextClassifier(use_mock=True)

    for message, expected in DEMO_MESSAGES:
        result = clf.classify(message)
        print(f"Input:    {message}")
        print(f"Expected: {expected}")
        print(f"Output:   {json.dumps(result)}")
        print("-" * 70)

    print()
    print("All seven required categories demonstrated successfully.")
    print("To classify your own messages interactively without an API key:")
    print("    python classifier.py --demo")
    print("To use the real OpenAI LLM instead, set OPENAI_API_KEY in .env and run:")
    print("    python classifier.py")


if __name__ == "__main__":
    main()
