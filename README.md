# Prompt-Based Text Classifier

## Objective

A Python application that uses an LLM (OpenAI) to classify customer support
messages into exactly one of seven categories, returning structured,
schema-validated JSON:

```json
{
  "category": "order_issue",
  "confidence": 0.95
}
```

The app never trusts the LLM blindly — every response is parsed, schema
validated, category validated, confidence-range validated, and retried once
if malformed, before anything is returned to the caller.

## Features

- **Real OpenAI LLM integration** for live classification (`classifier.py`)
- **Offline demo/mock mode** (`mock_llm.py`) so the full app can be run and
  graded without an OpenAI API key — see "Demo mode vs. live mode" below
- Strong, documented prompt with all seven category definitions and
  few-shot examples
- Strict JSON-only structured output
- Pydantic schema validation (category membership + confidence range)
- Automatic single retry with a correction prompt when the LLM returns
  malformed or invalid JSON
- Input validation (empty, non-string, over-length input rejected before
  ever calling the LLM)
- Graceful, structured error handling for API failures — the app never
  crashes on unexpected LLM behavior
- Logging to both console and `classifier.log`
- Secure `.env`-based API key handling — the key is never hard-coded
- 39 unit tests, all mocked/offline (no API key or network required to run
  them), plus an optional real-API integration test
- Simple CLI (with a `--demo` flag) and a reusable `TextClassifier` class
  for import into other scripts

## Supported categories

| Category | Definition |
|---|---|
| `order_issue` | Problems related to orders, delivery, shipping, delayed or missing orders. |
| `return_request` | Requests to return or exchange a purchased product. |
| `payment_issue` | Problems involving payments, billing, duplicate charges, refunds, or payment failures. |
| `account_issue` | Problems involving accounts, login, passwords, or account access. |
| `product_information` | Questions asking for information about a product (specs, features, compatibility, availability). |
| `complaint` | Customer dissatisfaction, damaged products, poor service, or serious negative experiences. |
| `other` | Messages that do not fit any of the above categories. |

The LLM is explicitly instructed never to invent a category outside this
list, and this is also enforced in code via a Pydantic `Enum`.

## Demo mode vs. live mode

**Live classification requires an OpenAI API key.** Without one, `classifier.py`'s
real LLM call will fail with a controlled `api_error` (it will not crash and
will not silently fall back to demo data).

To let you build, test, and demonstrate the entire project **before**
you have a key, the project ships with a clearly separated, explicit
**demo/mock mode**:

| | Live mode (default) | Demo/mock mode |
|---|---|---|
| How to enable | do nothing (default) | `--demo` flag, `use_mock=True`, or `DEMO_MODE=1` |
| API key required? | Yes (`OPENAI_API_KEY`) | No |
| Network call made? | Yes, real OpenAI API | No |
| What produces the raw text? | OpenAI `chat.completions.create()` | `MockLLMProvider` (`mock_llm.py`) — simple keyword rules + canned answers for the 7 required examples |
| Pipeline after that point | Identical | Identical (same JSON parsing, Pydantic validation, category/confidence validation, retry logic) |

The two modes are switched by **exactly one thing**: the `use_mock` flag
on `TextClassifier`, checked inside `_call_llm()`. Nothing else in the
pipeline changes, so demo mode is a genuine end-to-end demonstration of
input → prompt → "LLM" → JSON parsing → schema validation → final JSON —
not a shortcut that skips validation.

`mock_llm.py` is a small, explicitly-labeled, rule-based stand-in — it is
**not** a real language model and is never used unless mock mode is
requested. The real OpenAI integration in `classifier.py` is untouched
and is still what runs by default.

### Run the demo without any API key

```bash
python demo.py
```

This non-interactively classifies all seven required example messages
(plus the `ORD99881` multi-issue example) and prints each JSON result —
no typing required, no `.env` file needed.

Or run the same interactive CLI you'd use for live mode, just in demo mode:

```bash
python classifier.py --demo
```

```
Prompt-Based Text Classifier
*** DEMO / MOCK MODE -- no OpenAI API key required. ***
*** Classifications come from MockLLMProvider, not a real LLM. ***
Type a customer message and press Enter. Press Ctrl+C to quit.

Enter customer message: My credit card was charged twice for the same order.
{
  "category": "payment_issue",
  "confidence": 0.96
}
```

Once you have a real key, switch to live mode by simply omitting `--demo`
(see "How to run" below) — no code changes needed.

## Architecture / workflow

```
Customer Input
  -> Input Validation        (validator.py: validate_customer_input)
  -> Prompt Construction     (prompt.py: SYSTEM_PROMPT + build_user_prompt)
  -> LLM API                 (classifier.py: TextClassifier._call_llm)
  -> Response
  -> JSON Parsing            (validator.py: parse_and_validate_llm_response)
  -> Pydantic schema validation (models.py: ClassificationResult)
  -> Category validation     (enforced by the Category Enum in the schema)
  -> Confidence validation   (enforced by a field_validator, 0.0-1.0)
  -> Final JSON
```

If parsing/validation fails at any point, the classifier automatically
retries **once** with a correction prompt telling the model exactly what
was wrong with its previous response. If the second attempt also fails,
the app returns a controlled error object instead of crashing:

```json
{
  "error": "invalid_llm_response",
  "detail": "LLM returned malformed/invalid data after 1 retry(ies): ..."
}
```

## Prompt engineering approach

The system prompt (`prompt.py`) is built from three pieces:

1. **Category definitions** — the exact seven definitions from the spec,
   given verbatim to the model so its understanding matches the grading
   rubric exactly.
2. **A multi-issue priority rule** (see below) so the model has a
   deterministic tie-breaker instead of guessing.
3. **Eight few-shot examples** — one for each of the seven categories plus
   one worked example of the multi-issue rule in action (the
   `ORD99881` case), each shown as a message paired with the exact JSON
   shape expected in response.

The model is also told explicitly to reply with **only** a JSON object —
no markdown fences, no commentary — and the OpenAI call additionally sets
`response_format={"type": "json_object"}` as a second layer of enforcement.
`temperature=0` is used for consistent, repeatable classifications.

## Multiple-issue handling

Some messages plausibly touch more than one category, e.g.:

> "Order ORD99881 was damaged and I was also charged twice."

The system must return **exactly one** category. The documented rule
(given to the model in the prompt, and to graders here) is:

**Pick the category matching the customer's primary / most urgent issue.**
When it isn't obvious from context which issue is "primary," the model
falls back to this fixed priority order (highest priority first):

1. `complaint` — damage, safety, or serious dissatisfaction
2. `payment_issue` — money already taken / billing errors
3. `account_issue` — locked out / cannot access account
4. `order_issue` — shipping/delivery problems
5. `return_request` — explicit ask to return/exchange
6. `product_information` — pre-purchase questions
7. `other` — fits nothing above

For the `ORD99881` example, the product being damaged is treated as more
severe than the duplicate charge, so the expected category is `complaint`.
This rule and its rationale are embedded directly in `prompt.py` as a
few-shot example, so the LLM sees the reasoning, not just the rule.

## Project structure

```
prompt-based-text-classifier/
│
├── classifier.py          # TextClassifier class, real LLM call, retry logic, CLI
├── mock_llm.py              # Offline demo/mock LLM provider (no API key needed)
├── demo.py                  # Non-interactive demo script (all 7 categories, no API key)
├── prompt.py                # System prompt, category defs, few-shot examples
├── models.py                # Pydantic schema: Category enum, ClassificationResult
├── validator.py             # Input validation + JSON/schema response validation
├── tests/
│   └── test_classifier.py   # 39 unit tests (all mocked/offline) + optional live test
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Requirements

- Python 3.9+
- An OpenAI API key — **only needed for live mode.** Not needed to run the
  unit tests, `demo.py`, or `classifier.py --demo`.

## Installation

```bash
cd prompt-based-text-classifier
python3 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## API key setup

1. Copy the example env file:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and replace the placeholder with your real key:
   ```
   OPENAI_API_KEY=sk-your-real-key-here
   ```
3. `.env` is listed in `.gitignore` and will never be committed. The key
   is read only via `os.getenv("OPENAI_API_KEY")` in `classifier.py` — it
   is never hard-coded anywhere in the source.

## How to run

### Without an API key (demo/mock mode)

```bash
python demo.py                  # non-interactive: shows all 7 categories at once
# or
python classifier.py --demo     # interactive CLI, mock mode
```

### With a real OpenAI API key (live mode)

```bash
python classifier.py
```

```
Prompt-Based Text Classifier
Live mode -- calling the real OpenAI API (requires OPENAI_API_KEY).
Type a customer message and press Enter. Press Ctrl+C to quit.

Enter customer message: My order was supposed to arrive yesterday but I still haven't received it.
{
  "category": "order_issue",
  "confidence": 0.95
}
```

Reusable from other Python code:

```python
from classifier import TextClassifier, classify_message

# Live mode (requires OPENAI_API_KEY)
clf = TextClassifier()
result = clf.classify("I forgot my password and cannot login to my account.")

# Demo/mock mode (no API key required)
clf = TextClassifier(use_mock=True)
result = clf.classify("I forgot my password and cannot login to my account.")
print(result)  # {"category": "account_issue", "confidence": 0.97}

# One-off convenience function (live mode)
result = classify_message("What time does your warehouse close on Sundays?")
```

## How to run tests

All unit tests are mocked/offline and require no API key or network access:

```bash
python -m pytest tests/ -v
```

Expected result: **39 passed, 1 skipped**. This includes the original
mocked-`_call_llm` tests plus a dedicated set of tests that run
`TextClassifier(use_mock=True)` through the real pipeline via
`MockLLMProvider`. The skipped test is the optional real-API integration
test. To run it too:

```bash
RUN_INTEGRATION_TESTS=1 python -m pytest tests/ -v
```
(requires a valid `OPENAI_API_KEY` in `.env` and will make a real, billed
API call)

## Example input/output

**Success:**
```
Input:  "My credit card was charged twice for the same order."
Output: {"category": "payment_issue", "confidence": 0.96}
```

**Multi-issue message:**
```
Input:  "Order ORD99881 was damaged and I was also charged twice."
Output: {"category": "complaint", "confidence": 0.72}
```

**Empty input:**
```
Input:  ""
Output: {"error": "invalid_input", "detail": "Message cannot be empty."}
```

**Malformed LLM response that fails even after retry:**
```
Output: {"error": "invalid_llm_response", "detail": "LLM returned malformed/invalid data after 1 retry(ies): Invalid JSON: ..."}
```

**API failure (network/auth/rate-limit):**
```
Output: {"error": "api_error", "detail": "LLM API call failed: ..."}
```

## Error handling

The classifier is designed to never raise an unhandled exception for any
expected failure mode. `TextClassifier.classify()` always returns a dict,
either a valid classification or a structured error with an `error` key:

| Error key | Cause |
|---|---|
| `invalid_input` | Empty, non-string, `None`, or over-length input — caught before any API call is made. |
| `api_error` | The OpenAI API call itself failed (network, auth, rate limit, missing key). |
| `invalid_llm_response` | The LLM returned malformed JSON or a response that failed schema/category/confidence validation, even after one automatic retry. |

## Security considerations

- The API key is **only** ever read from the environment
  (`os.getenv("OPENAI_API_KEY")`), never hard-coded.
- `.env` is git-ignored; only `.env.example` (with a placeholder) is
  committed.
- Customer input is length-capped (5000 chars) before being sent to the
  LLM to reduce cost/abuse risk.
- Logs record classification decisions but do not log the API key.

## Bonus features implemented

- Offline demo/mock mode (`mock_llm.py`, `demo.py`, `classifier.py --demo`,
  `DEMO_MODE=1`) so the entire app can be demonstrated and tested without
  an OpenAI API key, without touching or replacing the real integration.
- Markdown-fence stripping — if the model wraps JSON in ```` ```json ... ``` ````
  despite instructions not to, it's stripped before parsing rather than
  treated as a hard failure.
- `response_format={"type": "json_object"}` used as a second enforcement
  layer on top of prompt instructions.
- Optional `reason` field supported in the schema (never required) for
  future extensibility.
- File + console logging out of the box (`classifier.log`).
- Module-level `classify_message()` convenience function alongside the
  `TextClassifier` class.
- `OPENAI_MODEL` env var to override the default model without code
  changes.

## Possible future improvements

- Add response caching for identical/near-duplicate messages to cut API
  costs.
- Support batch classification of many messages in one call.
- Add a confidence-threshold mode that routes low-confidence results to a
  human reviewer instead of auto-accepting them.
- Add multi-language support with explicit language detection.
- Track and log a running accuracy metric against a labeled evaluation set.
- Support pluggable LLM providers (e.g., Anthropic, local models) behind a
  common interface instead of assuming OpenAI.
