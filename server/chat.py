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

# Generic conversational framing words only (never dish-specific words)
_LEAD_FILLER_RE = re.compile(
    r"^(?:"
    r"can you |could you |please |i want |i'd like |i would like |"
    r"find(?: me)? |show(?: me)? |give(?: me)? |suggest(?: me)? |recommend(?: me)? |"
    r"search(?: for)? |looking for |recipes? similar to |something similar to |"
    r"dishes? similar to |similar to |recipes? like |dishes? like |something like |"
    r"like |a |an |the "
    r")+",
    flags=re.IGNORECASE,
)
_TRAIL_FILLER_RE = re.compile(
    r"(?:\s+(?:please|recipes?|dishes?|meal|meals|food|options?|but|and|or))+\s*$",
    flags=re.IGNORECASE,
)
_STOP_CONNECTOR_RE = re.compile(r"\b(?:but|with|without|that is|that's|please)\b", flags=re.IGNORECASE)
_EXPLICIT_ING_RE = re.compile(r"^\s*([^:.\n]+?)\s*(?::|\.\s*ingredients\s*:)\s*(.+)$", flags=re.IGNORECASE)


def extract_dietary_filters(text: str) -> list[str]:
    """Detect supported dietary filters (vegetarian, vegan, gluten-free) in text."""
    return [term for term, pattern in _DIETARY_PATTERNS if pattern.search(text or "")]


def extract_dish_and_ingredients(text: str) -> tuple[str | None, list[str], list[str]]:
    """Generically extract (dish_name, ingredients, dietary_filters) without an LLM."""
    raw = (text or "").strip()
    filters = extract_dietary_filters(raw)

    # Explicit "Dish: ing1, ing2" or "Dish. Ingredients: ing1, ing2" format
    explicit = _EXPLICIT_ING_RE.match(raw)
    if explicit:
        name_part = explicit.group(1).strip()
        ing_part = explicit.group(2).strip().rstrip(".")
        for _, pat in _DIETARY_PATTERNS:
            name_part = pat.sub(" ", name_part)
        name_part = re.sub(r"\s{2,}", " ", name_part).strip(" -–—,.;:!?")
        ingredients = [x.strip() for x in ing_part.split(",") if x.strip()]
        return (name_part or None), ingredients, filters

    # Remove dietary terms and generic conversational framing
    cleaned = raw
    for _, pat in _DIETARY_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = _STOP_CONNECTOR_RE.sub(" ", cleaned)
    cleaned = cleaned.strip(" -–—,.;:!?")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    for _ in range(3):
        cleaned = _LEAD_FILLER_RE.sub("", cleaned).strip(" -–—,.;:!?")
        cleaned = _TRAIL_FILLER_RE.sub("", cleaned).strip(" -–—,.;:!?")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    return (cleaned or None), [], filters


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

    dish_name, parsed_ingredients, filters = extract_dish_and_ingredients(last_msg)

    if LLM_PROVIDER != "anthropic" or not client:
        return {
            "intent": "recommend",
            "name": dish_name,
            "ingredients": parsed_ingredients,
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
            "name": parsed.get("name") or dish_name,
            "ingredients": [str(x).strip() for x in ingredients if str(x).strip()] or parsed_ingredients,
            "filters": filters,
            "query_text": query_text,
        }
    except Exception:
        logger.exception("Failed to parse intent/query from Anthropic response; falling back to rule parser.")
        return {
            "intent": "recommend",
            "name": dish_name,
            "ingredients": parsed_ingredients,
            "filters": filters,
            "query_text": last_msg,
        }


def _format_fallback_reply(
    results: list[dict],
    filters: list[str] | None = None,
    matched_recipes: list[dict] | None = None,
    matched_satisfies_filters: bool = True,
) -> str:
    sections = []
    if matched_recipes:
        names = [m["name"] for m in matched_recipes]
        preview = ", ".join(names[:5])
        if len(names) > 5:
            preview += f", ... (+{len(names) - 5} more)"
        if matched_satisfies_filters:
            sections.append(f"Matched recipes used ({len(names)}): {preview}")
        else:
            sections.append(f"Reference recipes used ({len(names)}, unfiltered): {preview}")

    if not results:
        if filters:
            sections.append(f"No recommendations matched your filter(s): {', '.join(filters)}.")
        else:
            sections.append("No matching recommendations found.")
        return "\n\n".join(sections)

    header = f"Recommendations ({len(results)})"
    if filters:
        header += f" (filtered by: {', '.join(filters)})"
    header += ":\n"
    lines = [f"- {r['name']} (similarity: {r['score']:.3f})" for r in results]
    sections.append(header + "\n".join(lines))
    return "\n\n".join(sections)


def generate_reply(
    intent: str,
    messages: list[dict],
    results: list[dict],
    filters: list[str] | None = None,
    matched_recipes: list[dict] | None = None,
    matched_satisfies_filters: bool = True,
    not_found_name: str | None = None,
    needs_dish: bool = False,
    low_ingredients_match: dict | None = None,
) -> str:
    if intent == "other":
        return "I can only help you find recipes! Try telling me some ingredients you have or a dish you'd like to make."

    if low_ingredients_match is not None and not results:
        ings = low_ingredients_match.get("ingredients") or []
        ing_desc = f"({', '.join(ings)})" if ings else "(none listed)"
        name = low_ingredients_match["name"]
        return (
            f'The only match I found is "{name}", which has only {len(ings)} ingredient(s) {ing_desc} — '
            "too few for reliable similarity search. "
            f'Please share more ingredients (for example: "{name}: ingredient 1, ingredient 2, ingredient 3").'
        )

    if needs_dish and not results:
        return (
            "Please tell me a dish name or share some ingredients "
            '(for example: "dosa" or "Dosa: rice, urad dal, salt") '
            "so I can find similar recipes."
        )

    if not_found_name and not results:
        return (
            f'I couldn\'t find "{not_found_name}" in the recipe index. '
            f'Please share its ingredients (for example: "{not_found_name}: ingredient 1, ingredient 2") '
            "or use the Find Similar Recipe form below."
        )

    if not results:
        return _format_fallback_reply(results, filters, matched_recipes, matched_satisfies_filters)

    if LLM_PROVIDER != "anthropic" or not client:
        return _format_fallback_reply(results, filters, matched_recipes, matched_satisfies_filters)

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
        return _format_fallback_reply(results, filters, matched_recipes, matched_satisfies_filters)
