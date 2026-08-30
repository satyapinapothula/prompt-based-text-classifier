"""
prompt.py
---------
All prompt-engineering logic lives here, separate from the API-calling
and validation code, so the prompt can be iterated on independently.
"""

CATEGORY_DEFINITIONS = """
1. order_issue
   Problems related to orders, delivery, shipping, delayed or missing orders.

2. return_request
   Requests to return or exchange a purchased product.

3. payment_issue
   Problems involving payments, billing, duplicate charges, refunds, or
   payment failures.

4. account_issue
   Problems involving accounts, login, passwords, or account access.

5. product_information
   Questions asking for information about a product, such as
   specifications, features, compatibility, or availability.

6. complaint
   Customer dissatisfaction, damaged products, poor service, or serious
   negative experiences.

7. other
   Messages that do not fit any of the above categories.
""".strip()

# Few-shot examples. These double as documentation of the "multiple
# issues -> pick ONE category" rule via the ORD99881 example.
FEW_SHOT_EXAMPLES = """
Example 1
Message: "My order was supposed to arrive yesterday but I still haven't received it."
Output: {"category": "order_issue", "confidence": 0.97}

Example 2
Message: "I don't like the product and would like to return it."
Output: {"category": "return_request", "confidence": 0.95}

Example 3
Message: "My credit card was charged twice for the same order."
Output: {"category": "payment_issue", "confidence": 0.96}

Example 4
Message: "I forgot my password and cannot login to my account."
Output: {"category": "account_issue", "confidence": 0.97}

Example 5
Message: "Can you tell me whether this laptop has 16GB RAM?"
Output: {"category": "product_information", "confidence": 0.94}

Example 6
Message: "The product I received is completely damaged and unusable."
Output: {"category": "complaint", "confidence": 0.93}

Example 7
Message: "What time does your warehouse close on Sundays?"
Output: {"category": "other", "confidence": 0.9}

Example 8 (multiple issues -> pick the PRIMARY/most severe issue)
Message: "Order ORD99881 was damaged and I was also charged twice."
Output: {"category": "complaint", "confidence": 0.72}
Note: The product being damaged is the more severe, primary issue
(a quality/complaint problem) compared to the secondary billing
mention, so "complaint" is chosen over "payment_issue". See the
MULTI-ISSUE RULE below for the exact tie-break order.
""".strip()

MULTI_ISSUE_RULE = """
MULTI-ISSUE RULE (when a message could match more than one category):
Select exactly ONE category representing the PRIMARY / most important
issue, using this priority order when severity is not obvious:
  1. complaint            (damage, safety, serious dissatisfaction)
  2. payment_issue        (money already taken / billing errors)
  3. account_issue        (locked out / cannot access account)
  4. order_issue          (shipping/delivery problems)
  5. return_request       (explicit ask to return/exchange)
  6. product_information  (pre-purchase questions)
  7. other                (fits nothing above)
Pick the category matching the customer's most urgent / primary
complaint. Never return more than one category.
""".strip()

SYSTEM_PROMPT = f"""
You are a precise customer-support message classifier.

Classify the customer's message into EXACTLY ONE of the following
seven categories. Never invent a category that is not in this list.

CATEGORY DEFINITIONS:
{CATEGORY_DEFINITIONS}

{MULTI_ISSUE_RULE}

FEW-SHOT EXAMPLES:
{FEW_SHOT_EXAMPLES}

OUTPUT FORMAT (STRICT):
Respond with ONLY a single JSON object and nothing else - no markdown
code fences, no explanation, no extra text before or after it. The
JSON object MUST have exactly this shape:

{{"category": "<one_of_the_seven_category_values>", "confidence": <float between 0.0 and 1.0>}}

Rules:
- "category" must be one of: order_issue, return_request, payment_issue,
  account_issue, product_information, complaint, other.
- "confidence" must be a number between 0.0 and 1.0 (inclusive)
  reflecting how certain you are.
- Do not include any keys other than "category" and "confidence"
  unless explicitly asked to add a "reason".
- Do not wrap the JSON in markdown/backticks.
""".strip()


def build_user_prompt(message: str) -> str:
    """Build the user-turn prompt for a given customer message."""
    return f'Classify this customer message:\n"""\n{message}\n"""'


def build_correction_prompt(previous_raw_output: str, error_detail: str) -> str:
    """Build a follow-up correction prompt used on retry when the LLM
    returned malformed or invalid JSON on the first attempt.
    """
    return (
        "Your previous response could not be parsed as valid JSON matching "
        "the required schema.\n"
        f"Previous response:\n{previous_raw_output}\n"
        f"Problem detected: {error_detail}\n\n"
        "Please respond again with ONLY a single valid JSON object of the "
        'exact shape {"category": "<category>", "confidence": <0.0-1.0>}, '
        "with no markdown formatting, no code fences, and no extra text."
    )
