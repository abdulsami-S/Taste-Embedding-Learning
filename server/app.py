import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from server.chat import generate_reply, get_intent_and_query
from server.retrieval import embed_recipe, embed_text, get_recipe_count, load_all, top_k

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = PROJECT_ROOT / "client"

USER_MSG_MAX_LEN = 500
ASSISTANT_MSG_MAX_LEN = 4000


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "null"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimilarRequest(BaseModel):
    name: str
    ingredients: List[str]
    k: int = Field(default=5, ge=1, le=10)

    @field_validator("name")
    @classmethod
    def name_non_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Recipe name cannot be empty.")
        return v

    @field_validator("ingredients")
    @classmethod
    def ingredients_non_empty(cls, v: List[str]) -> List[str]:
        cleaned = [item.strip() for item in v if item.strip()]
        if not cleaned:
            raise ValueError("At least one ingredient is required.")
        return cleaned


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @model_validator(mode="after")
    def validate_content_length(self):
        limit = USER_MSG_MAX_LEN if self.role == "user" else ASSISTANT_MSG_MAX_LEN
        if len(self.content) > limit:
            raise ValueError(f"{self.role} message exceeds maximum length of {limit} characters.")
        return self


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "recipes": get_recipe_count()}


@app.post("/similar")
def similar(req: SimilarRequest):
    try:
        vec = embed_recipe(req.name, req.ingredients)
        results = top_k(vec, req.k)
        return {"results": results}
    except Exception:
        logger.exception("Error processing /similar request")
        raise HTTPException(status_code=500, detail="Internal server error during similarity search.")


@app.post("/chat")
def chat(req: ChatRequest):
    messages = [m.model_dump() for m in req.messages[-10:]]
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if not messages:
        raise HTTPException(status_code=400, detail="At least one user message is required.")

    try:
        query_info = get_intent_and_query(messages)
        intent = query_info["intent"]
        filters = query_info.get("filters") or []

        results = []
        if intent == "recommend":
            name = query_info.get("name")
            ingredients = query_info.get("ingredients")
            if name and ingredients:
                vec = embed_recipe(name, ingredients)
            else:
                vec = embed_text(query_info["query_text"])
            results = top_k(vec, req.k, required_terms=filters)

        reply = generate_reply(intent, messages, results, filters=filters)

        return {
            "reply": reply,
            "query": query_info,
            "results": results,
        }
    except Exception:
        logger.exception("Error processing /chat request")
        raise HTTPException(status_code=500, detail="Internal server error during chat processing.")


# Mount client folder as static files
if CLIENT_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(CLIENT_DIR), html=True), name="client")
