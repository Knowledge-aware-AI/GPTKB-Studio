"""Model request failures that asking again cannot fix.

When a prompt is longer than the model's context window, the endpoint rejects
the request; when prompt and answer together reach the window (or the
endpoint's output limit), the answer comes back cut off, which for elicitation
means unparsable JSON. With the same prompt both happen again on every try, so
the runs neither retry such a request nor the item it belongs to, and they say
what happened instead of reporting a generic request or parsing failure.
"""

from __future__ import annotations

from typing import Any

# Phrases endpoints use when a prompt does not fit: OpenAI ("maximum context
# length", code context_length_exceeded), vLLM and OpenRouter ("This model's /
# endpoint's maximum context length is ..."), LiteLLM (ContextWindowExceededError),
# and other proxies ("prompt is too long"). Also used by app/endpoints.py, which
# keeps this fact when it replaces an unknown endpoint's error text.
CONTEXT_PHRASES = (
    "context length", "context_length", "context window", "contextwindow", "maximum context",
    "prompt is too long", "input is too long", "too many input tokens", "reduce the length",
)


class ContextWindowExceeded(Exception):
    """The prompt, or prompt plus answer, does not fit the model. `text` is
    the cut-off answer, if one came back. `at_answer_limit`: the answer was
    cut off by the run's own limit on answer length, not by the model."""

    def __init__(self, message: str, text: str | None = None, at_answer_limit: bool = False) -> None:
        super().__init__(message)
        self.text = text
        self.at_answer_limit = at_answer_limit


def context_window_error(exc: Exception, model: str) -> ContextWindowExceeded | None:
    """The ContextWindowExceeded for a failed request, if that is why it failed."""
    status = getattr(exc, "status_code", None)
    if status not in (None, 400, 413, 422):
        return None
    text = f"{type(exc).__name__} {exc}".lower()
    if not any(phrase in text for phrase in CONTEXT_PHRASES):
        return None
    return ContextWindowExceeded(
        f"the prompt does not fit the context window of {model} (endpoint said: {str(exc)[:240]})"
    )


def cut_off_error(response: Any, model: str) -> ContextWindowExceeded | None:
    """The ContextWindowExceeded for an answer that stopped at the length
    limit (finish_reason "length"), or None for a complete answer."""
    choices = getattr(response, "choices", None) or []
    if not choices or getattr(choices[0], "finish_reason", None) != "length":
        return None
    usage = getattr(response, "usage", None)
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    sizes = (f" ({prompt} prompt tokens + {completion} answer tokens)"
             if prompt is not None and completion is not None else "")
    return ContextWindowExceeded(
        f"the answer of {model} was cut off: it reached the model's context window or output limit{sizes}",
        getattr(getattr(choices[0], "message", None), "content", None) or "",
    )


# Answers that mean the key cannot be used at all, for any request: retrying,
# or moving on to the next item, would only fail again (slowly, with retries).
# OpenRouter: 402 when the account or key has no credits left, 403 with
# "key limit" when the key's own spending limit is used up. OpenAI: 429 with
# code insufficient_quota when the account's budget is used up. Any: 401 for a
# rejected key.
NO_CREDIT_PHRASES = ("insufficient_quota", "insufficient credits", "key limit", "credit limit", "out of credits")


class EndpointUnusable(Exception):
    """The endpoint refuses the key: the run stops and can be resumed once
    the key works again. `reason` is "no_credits" or "key_rejected"."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def endpoint_unusable_error(exc: Exception, provider: str) -> EndpointUnusable | None:
    """The EndpointUnusable for a failed request, if the key cannot be used."""
    status = getattr(exc, "status_code", None)
    text = str(exc)
    lower = text.lower()
    said = f" ({provider} said: {text[:200]})"
    if status == 402 or (status in (403, 429) and any(phrase in lower for phrase in NO_CREDIT_PHRASES)):
        return EndpointUnusable(
            "no_credits",
            f"The {provider} API key has no credits left{said}. The run was stopped: add credits (or raise "
            f"the key's limit), then resume it.",
        )
    if status == 401:
        return EndpointUnusable(
            "key_rejected",
            f"{provider} rejected the API key{said}. The run was stopped: check the key, then resume the run "
            f"with a valid one.",
        )
    return None
