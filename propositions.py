import json
import os

import httpx
from dotenv import load_dotenv

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """Decompose the passage into propositions: short, self-contained facts.
Rules:
- One fact in each proposition.
- Replace every pronoun with the name it points to, so the proposition makes sense alone.
- Keep numbers, names, formulas, and terms exactly as written.
- Do not add anything that is not in the passage.
- Skip text that has no fact (page furniture, empty headings).

Passage:
"""

_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "propositions",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"propositions": {"type": "array", "items": {"type": "string"}}},
            "required": ["propositions"],
            "additionalProperties": False,
        },
    },
}


class OpenRouterExtractor:
    """Asks a model on OpenRouter to rewrite one passage as a list of propositions."""

    def __init__(self, model: str, api_key: str | None = None, timeout: float = 120) -> None:
        load_dotenv()  # reads .env; real environment variables win
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY in .env or the environment")
        self._model = model
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
            transport=httpx.HTTPTransport(retries=3),
        )

    def __call__(self, passage: str) -> list[str]:
        response = self._client.post(OPENROUTER_URL, json={
            "model": self._model,
            "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT + passage}],
            "response_format": _SCHEMA,
        })
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        found = json.loads(content)["propositions"]
        return [p.strip() for p in found if p.strip()]
