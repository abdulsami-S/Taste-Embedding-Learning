import json
import logging
import os
import re

import anthropic
from dotenv import load_dotenv

from src.utils import PROJECT_ROOT

logger = logging.getLogger(__name__)
load_dotenv(PROJECT_ROOT / ".env")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower().strip()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001")

client = None
if LLM_PROVIDER == "anthropic":
    if ANTHROPIC_API_KEY:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    else:
        logger.warning(
            "LLM_PROVIDER=anthropic is set, but ANTHROPIC_API_KEY is empty. "
            "Falling back to non-LLM mode."
        )

_DIETARY_PATTERNS = [
    ("vegetarian", re.compile(r"\bvegetarian\b", flags=re.IGNORECASE)),
    ("vegan", re.compile(r"\bvegan\b", flags=re.IGNORECASE)),
    ("gluten-free", re.compile(r"\bgluten[-\s]+free\b", flags=re.IGNORECASE)),
]


def extract_dietary_filters(text: str) -> list[str]:
    """Detect supported dietary filters (vegetarian, vegan, gluten-free) in text."""
    return [term for term, pattern in _DIETARY_PATTERNS if pattern.search(text or "")]


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


def get_intent_and_query(messages: list[dict]) -> dict:
    last_msg = ""
    for msg in reversed(messages):
        if msg["role"] == "user":
            last_msg = msg["content"]
            break

    filters = extract_dietary_filters(last_msg)

    if LLM_PROVIDER != "anthropic" or not client:
        return {
            "intent": "recommend",
            "name": None,
            "ingredients": [],
            "filters": filters,
            "query_text": last_msg,
        }

    prompt = f"""
You must understand the user's intent from the chat history. The user may be asking for recipe recommendations or something else.
Please output ONLY a JSON object with this exact schema:
{{
  "intent": "recommend" | "other",
  "name": "recipe name if provided, else null",
  "ingredients": ["ingredient1", "ingredient2"],
  "query_text": "the user's last message"
}}
Do not include any other text or markdown formatting. Output raw JSON only.
Chat history:
{json.dumps(messages, indent=2)}
"""
    try:
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        content = _strip_code_fences(response.content[0].text)
        parsed = json.loads(content)
        intent = parsed.get("intent")
        if intent not in ("recommend", "other"):
            intent = "recommend"
        ingredients = parsed.get("ingredients")
        if not isinstance(ingredients, list):
            ingredients = []
        query_text = parsed.get("query_text") or last_msg
        return {
            "intent": intent,
            "name": parsed.get("name") or None,
            "ingredients": [str(x).strip() for x in ingredients if str(x).strip()],
            "filters": filters,
            "query_text": query_text,
        }
    except Exception:
        logger.exception("Failed to parse intent/query from Anthropic response; falling back to raw query.")
        return {
            "intent": "recommend",
            "name": None,
            "ingredients": [],
            "filters": filters,
            "query_text": last_msg,
        }


def _format_fallback_reply(results: list[dict], filters: list[str] | None = None) -> str:
    if not results:
        if filters:
            return f"No recipes matched your filter(s): {', '.join(filters)}."
        return "No matching recipes found."

    header = "Here are some recommendations"
    if filters:
        header += f" (filtered by: {', '.join(filters)})"
    header += ":\n"
    lines = [f"- {r['name']} (similarity: {r['score']:.3f})" for r in results]
    return header + "\n".join(lines)


def generate_reply(
    intent: str,
    messages: list[dict],
    results: list[dict],
    filters: list[str] | None = None,
) -> str:
    if intent == "other":
        return "I can only help you find recipes! Try telling me some ingredients you have or a dish you'd like to make."

    if not results:
        return _format_fallback_reply(results, filters)

    if LLM_PROVIDER != "anthropic" or not client:
        return _format_fallback_reply(results, filters)

    results_context = json.dumps(
        [{"name": r["name"], "ingredients": r["ingredients"]} for r in results],
        indent=2,
    )

    system_prompt = (
        "You are a helpful recipe recommendation assistant.\n"
        "Based on the retrieved recipes provided below, write 3-5 sentences recommending them to the user.\n"
        "Rules:\n"
        "- NEVER mention any recipe that is not in the provided list.\n"
        "- Explain similarity using shared ingredients or dish type.\n"
        "- Be honest that similarity is based on ingredients and dish type, not exact flavor.\n"
        "- Do not invent facts, nutrition claims, or cooking instructions.\n\n"
        "Retrieved recipes:\n" + results_context
    )

    # Ensure conversation passed to Anthropic starts with a user message
    llm_messages = list(messages)
    while llm_messages and llm_messages[0]["role"] != "user":
        llm_messages.pop(0)

    try:
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=300,
            system=system_prompt,
            messages=llm_messages,
        )
        return response.content[0].text
    except Exception:
        logger.exception("Failed to generate reply with Anthropic; falling back to plain list.")
        return _format_fallback_reply(results, filters)
