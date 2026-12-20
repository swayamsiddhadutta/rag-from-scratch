"""One small interface over OpenAI and Gemini: embed() and chat().

Pick the provider with LLM_PROVIDER in .env.
"""
import os

from common import config


def embed(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Return one embedding vector per input text."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(_embed_batch(texts[i : i + batch_size]))
    return vectors


def chat(prompt: str, system: str | None = None) -> str:
    """Send a single prompt and return the model's text answer."""
    if config.LLM_PROVIDER == "gemini":
        from google.genai import types

        response = _gemini().models.generate_content(
            model=config.GEMINI_CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0),
        )
        return response.text or ""

    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = _openai().chat.completions.create(
        model=config.OPENAI_CHAT_MODEL, messages=messages, temperature=0
    )
    return response.choices[0].message.content or ""


def _embed_batch(texts: list[str]) -> list[list[float]]:
    if config.LLM_PROVIDER == "gemini":
        response = _gemini().models.embed_content(
            model=config.GEMINI_EMBED_MODEL, contents=texts
        )
        return [e.values for e in response.embeddings]
    response = _openai().embeddings.create(model=config.OPENAI_EMBED_MODEL, input=texts)
    return [d.embedding for d in response.data]


_clients: dict = {}


def _openai():
    if "openai" not in _clients:
        from openai import OpenAI

        _clients["openai"] = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _clients["openai"]


def _gemini():
    if "gemini" not in _clients:
        from google import genai

        _clients["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _clients["gemini"]
