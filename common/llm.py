"""One small interface over OpenAI and Gemini: embed() and chat().

Pick the provider with LLM_PROVIDER in .env.
"""
import os
import time

from common import config


def embed(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Return one embedding vector per input text."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(_with_retry(_embed_batch, texts[i : i + batch_size]))
        if len(texts) > batch_size:
            print(f"  embedded {len(vectors)}/{len(texts)}", flush=True)
    return vectors


def _with_retry(fn, *args, attempts: int = 8):
    """Call fn, waiting and retrying when the provider says we hit a rate limit.

    Free tiers cap requests per minute (Gemini free: 100 embeddings/min, and each
    text in a batch counts as one), so building an index has to slow down.
    """
    for attempt in range(attempts):
        try:
            return fn(*args)
        except Exception as e:  # provider SDKs use different error classes
            rate_limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "rate limit" in str(e).lower()
            if not rate_limited or attempt == attempts - 1:
                raise
            print("  rate limited, waiting 60s...", flush=True)
            time.sleep(60)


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


def chat_with_tools(messages: list[dict], tools: list[dict]):
    """One step of a tool-using conversation. The reply holds either text or `tool_calls`."""
    if config.LLM_PROVIDER != "openai":
        raise NotImplementedError("Tool use is only implemented for LLM_PROVIDER=openai.")
    response = _openai().chat.completions.create(
        model=config.OPENAI_CHAT_MODEL, messages=messages, tools=tools, temperature=0
    )
    return response.choices[0].message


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
