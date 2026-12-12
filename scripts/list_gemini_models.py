"""Print the Gemini model IDs your key can use, so GEMINI_GEN_MODEL / GEMINI_FAST_MODEL in .env are real.

    python -m scripts.list_gemini_models
"""
from google import genai

from config import settings


def main() -> None:
    client = genai.Client(api_key=settings.gemini_api_key or None)
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if not actions or "generateContent" in actions or "embedContent" in actions:
            print(f"{m.name:60s} {','.join(actions)}")


if __name__ == "__main__":
    main()
