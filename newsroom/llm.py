"""The only door to OpenRouter.

Every call goes through chat() or ask(), so rate limits, retries, the spend cap and the
cost log live in one place.
"""
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, TypeVar

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from newsroom import ROOT

WRITER_MODEL = "anthropic/claude-haiku-5.5"
CHECKER_MODEL = "openai/gpt-6-luna"  # another vendor, so no model marks its own work

COST_LOG = ROOT / "results" / "cost_log.jsonl"
# Checked before every call. Calls already on their way can overshoot it, by less than a cent.
PROJECT_CAP_USD = float(os.environ.get("PROJECT_CAP_USD", "1.00"))
MAX_PARALLEL_CALLS = 8   # rate limit on our side
MAX_HTTP_RETRIES = 4     # 429 and 5xx, with exponential backoff (done by the openai client)
TIMEOUT_SECONDS = 90

_slots = threading.Semaphore(MAX_PARALLEL_CALLS)
_log_lock = threading.Lock()

Schema = TypeVar("Schema", bound=BaseModel)


class LLMError(RuntimeError):
    """The model gave no usable answer."""


class BudgetExceeded(LLMError):
    """The project spend cap is reached. No further call is made."""


@dataclass
class Call:
    """What one model call used. The sum of these is the trace."""
    name: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("OPENROUTER_API_KEY is missing. Copy .env.example to .env and fill it in.")
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=key,
        max_retries=MAX_HTTP_RETRIES,
        timeout=TIMEOUT_SECONDS,
    )


def total_spent() -> float:
    """Dollars spent by this project so far, from the cost log."""
    if not COST_LOG.exists():
        return 0.0
    with COST_LOG.open(encoding="utf-8") as file:
        return sum(json.loads(line)["cost_usd"] for line in file if line.strip())


def _log(call: Call) -> None:
    COST_LOG.parent.mkdir(exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **asdict(call)}
    with _log_lock, COST_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def chat(
    name: str,
    model: str,
    messages: list[dict[str, Any]],
    calls: list[Call],
    tools: list[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
    max_tokens: int = 4000,
) -> Any:
    """Make one model call. Appends what it used to `calls` and returns the message."""
    options: dict[str, Any] = {}
    if tools:
        options["tools"] = tools
    if response_format:
        options["response_format"] = response_format

    # OpenRouter can answer with status 200 and nothing in it, so an empty answer gets one more try.
    for _ in range(2):
        with _log_lock:
            spent = total_spent()
        if spent >= PROJECT_CAP_USD:
            raise BudgetExceeded(f"Project cap of {PROJECT_CAP_USD} USD reached ({spent:.4f} spent).")
        response, seconds = _send(name, model, messages, max_tokens, options)
        if response.usage:
            call = Call(
                name=name,
                model=model,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
                cost_usd=float(getattr(response.usage, "cost", None) or 0.0),
                seconds=seconds,
            )
            calls.append(call)
            _log(call)
        if response.choices:
            message = response.choices[0].message
            if message.content or message.tool_calls:
                return message
    raise LLMError(f"{name}: empty answer from {model}, twice")


def _send(name: str, model: str, messages: list, max_tokens: int, options: dict) -> tuple[Any, float]:
    with _slots:
        start = time.perf_counter()
        try:
            response = _client().chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                extra_body={
                    "usage": {"include": True},  # the real cost, not an estimate from a price list
                    "reasoning": {"effort": "low"},
                    # Without this, OpenRouter may choose a provider that ignores the JSON schema.
                    "provider": {"require_parameters": True, "data_collection": "deny"},
                },
                **options,
            )
        except OpenAIError as error:  # still failing after the client's own retries
            raise LLMError(f"{name}: {model} failed: {error}") from error
        return response, round(time.perf_counter() - start, 2)


def ask(
    name: str,
    model: str,
    messages: list[dict[str, Any]],
    schema: type[Schema],
    calls: list[Call],
    max_tokens: int = 4000,
) -> Schema:
    """Ask for an answer in a fixed JSON shape. One more try if it is broken, then give up."""
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
    }
    problem: ValidationError | None = None
    for _ in range(2):
        message = chat(name, model, messages, calls, response_format=response_format, max_tokens=max_tokens)
        try:
            return schema.model_validate_json(message.content or "")
        except ValidationError as error:
            problem = error
    raise LLMError(f"{name}: no valid {schema.__name__} after two tries") from problem
