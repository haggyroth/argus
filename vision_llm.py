"""
vision_llm.py
-------------
Qwen3.5-4B client via LM Studio's OpenAI-compatible API.

Two modes (Phase 2 + Phase 4):
  - process(): single-image tagging, called by pipeline Stage 4b
  - chat():    conversational tool-use loop, called by chat.py (Phase 4)
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config import LMS_BASE_URL, LMS_MODEL, CLIP_TAG_THRESHOLD


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class LLMUnavailableError(RuntimeError):
    """LM Studio is unreachable or no model is loaded."""
    pass


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """Represents a single tool call requested by the LLM in chat mode."""
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResult:
    refined_tags: list[str]   # final tags for XMP:Subject
    description: str          # factual sentence(s) for XMP:Description
    ai_real: str              # "ai-generated" | "photo"
    reasoning: str | None     # contents of <think> block, for debugging
    raw_response: str         # full model response, for debugging


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a photo metadata assistant. You will receive an image and a list of \
CLIP pre-scores. Your job is to produce accurate, concise metadata.

Rules:
- Tags must be lowercase and use hyphens for multi-word terms (e.g. "golden-hour")
- Prefer specific over generic ("border-collie" over "dog" if clearly identifiable)
- Aim for 5-10 tags
- The description must be a complete sentence, factual, not poetic
- For ai_real: lean toward "photo" unless you see clear AI generation artifacts\
"""

# JSON schema enforced by LM Studio's structured output (grammar-level constraint).
# This makes parse failures impossible and eliminates the need for retry logic.
_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "photo_metadata",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "refined_tags": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "description": {"type": "string"},
                "ai_real": {
                    "type": "string",
                    "enum": ["photo", "ai-generated"],
                },
            },
            "required": ["refined_tags", "description", "ai_real"],
            "additionalProperties": False,
        },
    },
}


class VisionLLM:
    """
    Thin wrapper around LM Studio's OpenAI-compatible API.

    Instantiate once per pipeline run. The underlying OpenAI client is
    reused across calls; no per-image connection overhead.
    """

    def __init__(self):
        from openai import OpenAI
        self._client = OpenAI(base_url=LMS_BASE_URL, api_key="lm-studio")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """
        Return True if LM Studio server is up and has at least one model loaded.

        Uses GET /v1/models (standard OpenAI endpoint). Does not raise —
        any failure returns False so the pipeline can degrade gracefully.
        """
        try:
            models = self._client.models.list()
            return len(models.data) > 0
        except Exception:
            return False

    def process(self, path: Path, clip_scores: dict[str, float]) -> LLMResult:
        """
        Send an image + CLIP scores to Qwen and return structured metadata.

        LM Studio's structured output (grammar-level JSON schema enforcement)
        guarantees valid JSON on every successful call — no retry needed.
        Raises LLMUnavailableError if the server is unreachable.
        """
        system_msg = {"role": "system", "content": _SYSTEM_PROMPT}
        user_msg = _build_user_message(path, clip_scores)

        raw = self._call([system_msg, user_msg])
        reasoning, clean = _strip_thinking(raw)

        # Structured output guarantees valid JSON; parse is always safe here
        parsed = _parse_json(clean)
        if parsed is None:
            raise ValueError(f"Structured output returned unparseable content: {raw!r}")

        return LLMResult(
            refined_tags=_coerce_list(parsed.get("refined_tags", [])),
            description=str(parsed.get("description", "")).strip(),
            ai_real=parsed.get("ai_real", "photo"),
            reasoning=reasoning,
            raw_response=raw,
        )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> tuple[str | None, list[ToolCall]]:
        """
        Single chat turn for the conversational agent (Phase 4).

        Sends ``messages`` to the LLM and returns (text, tool_calls).
        Exactly one of the two will be non-empty per call:
          - text      → LLM responded with prose; streamed to stdout in real time
          - tool_calls → LLM wants to call one or more tools

        When tools are provided we use *manual tool calling*: tool schemas are
        injected as a compact system-prompt block and the model outputs a small
        JSON object instead of native function-call tokens.  This bypasses
        Qwen3's thinking-mode / native-tool-call incompatibility in LM Studio.

        Raises LLMUnavailableError on connection failure.
        """
        try:
            if tools:
                # ── Manual tool-calling path ──────────────────────────────
                # Inject tool descriptions and convert any prior role:tool
                # messages to plain user messages so the history is valid
                # for a text-only endpoint.
                normalized = _normalize_for_manual_tools(messages, tools)

                response = self._client.chat.completions.create(
                    model=LMS_MODEL,
                    messages=normalized,
                    temperature=0.3,   # lower = more reliable JSON output
                    max_tokens=512,    # tool calls are short; text replies fit easily
                    stream=False,
                    response_format=_AGENT_ACTION_SCHEMA,  # guides model to correct JSON
                    extra_body={"enable_thinking": False},
                )
                msg = response.choices[0].message
                raw = (msg.content or "").strip()

                # Strip any stray thinking block from content
                _, raw = _strip_thinking(raw)

                # Try content first (ideal path — model generated JSON in content)
                tool_call = _parse_manual_tool_call(raw)
                if tool_call:
                    return None, [_unwrap_reply_tool(tool_call)]

                # LM Studio bug: when thinking is active + response_format is set,
                # the correct JSON is generated in reasoning_content but content
                # stays empty.  Extract from thinking block as primary fallback.
                reasoning = getattr(msg, "reasoning_content", None) or ""
                if reasoning:
                    _, clean = _strip_thinking(reasoning)
                    source = clean or reasoning
                    tool_call = _parse_manual_tool_call(source)
                    if tool_call:
                        return None, [_unwrap_reply_tool(tool_call)]
                    # Model thought but produced no parseable output — surface it
                    summary = source[:300].strip()
                    raw = f"[thinking: {summary}]"

                # Nothing usable — return whatever text we have
                if raw:
                    print(raw)
                return raw, []

            else:
                # ── Text-only turn — stream for responsive UX ─────────────
                stream = self._client.chat.completions.create(
                    model=LMS_MODEL,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=4096,
                    stream=True,
                )
                collected: list[str] = []
                in_think = False
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if not delta:
                        continue
                    # Strip <think> blocks from streamed output
                    if "<think>" in delta:
                        in_think = True
                    if not in_think:
                        print(delta, end="", flush=True)
                        collected.append(delta)
                    if "</think>" in delta:
                        in_think = False
                print()
                return "".join(collected).strip(), []

        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(f"LM Studio unreachable: {exc}") from exc

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> str:
        """Make one chat completion call. Raises LLMUnavailableError on connection failure."""
        try:
            response = self._client.chat.completions.create(
                model=LMS_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=_RESPONSE_SCHEMA,
            )
        except Exception as exc:
            raise LLMUnavailableError(f"LM Studio unreachable: {exc}") from exc

        msg = response.choices[0].message
        # LM Studio routes model output to reasoning_content when thinking mode
        # is active; fall back to it when content is empty.
        return msg.content or getattr(msg, "reasoning_content", None) or ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_user_message(path: Path, scores: dict[str, float]) -> dict:
    """Build the user turn: CLIP score summary + base64 image."""
    above = sorted(
        [(t, s) for t, s in scores.items() if s >= CLIP_TAG_THRESHOLD],
        key=lambda x: x[1], reverse=True,
    )
    near = sorted(
        [(t, s) for t, s in scores.items() if 0.18 <= s < CLIP_TAG_THRESHOLD],
        key=lambda x: x[1], reverse=True,
    )[:5]

    lines = ["CLIP pre-scores (cosine similarity, threshold 0.22):"]
    if above:
        lines.append(
            "  Above threshold: " + ", ".join(f"{t}: {s:.2f}" for t, s in above)
        )
    if near:
        lines.append(
            "  Near threshold:  " + ", ".join(f"{t}: {s:.2f}" for t, s in near)
        )
    if not above and not near:
        lines.append("  (no terms above 0.18 — image may be unusual)")

    score_text = "\n".join(lines)

    # Downscale to at most 1024px on the long edge before encoding.
    # Qwen processes images at a fixed internal resolution anyway, so raw pixels
    # beyond 1024px are pure transport overhead. A 24MP JPEG shrinks from ~8MB
    # to ~150KB, giving 3-10x faster round-trips. Also prevents OOM on very
    # large TIFFs.
    from PIL import Image
    import io as _io
    _MAX_EDGE = 1024
    with Image.open(path) as img:
        img.thumbnail((_MAX_EDGE, _MAX_EDGE), Image.LANCZOS)
        buf = _io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg"

    return {
        "role": "user",
        "content": [
            {"type": "text", "text": score_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ],
    }


def _strip_thinking(text: str) -> tuple[str | None, str]:
    """
    Extract the first <think>...</think> block from a model response.

    Returns (reasoning_text, response_without_think_block).
    Qwen3.5 emits these when thinking mode is on; they must be stripped
    before JSON parsing and must not be passed back in conversation history.
    """
    match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if match:
        reasoning = match.group(1).strip()
        clean = (text[: match.start()] + text[match.end() :]).strip()
        return reasoning, clean
    return None, text.strip()


def _parse_json(text: str) -> Optional[dict]:
    """
    Try to extract a JSON object from text. Returns None on failure.

    Attempts direct parse first, then falls back to extracting the first
    {...} block in case the model adds surrounding prose despite instructions.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def _coerce_list(value) -> list[str]:
    """Ensure refined_tags is always a list of strings regardless of model output."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return []


# ---------------------------------------------------------------------------
# Manual tool-calling schema
# ---------------------------------------------------------------------------

# Structured-output schema for the chat agent's tool-calling turn.
# Using response_format guides LM Studio's sampler to produce the correct
# JSON structure in reasoning_content (and in content when thinking is off).
# The special tool name "reply" signals a plain-text response; we unwrap it
# before returning to chat.py.
_AGENT_ACTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "agent_action",
        "schema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["tool", "args"],
        },
    },
}


# ---------------------------------------------------------------------------
# Manual tool-calling helpers
# ---------------------------------------------------------------------------

def _format_tools_as_prompt(tools: list[dict]) -> str:
    """
    Convert OpenAI tool schemas into a compact system-prompt block that
    instructs the model to output a small JSON object instead of native
    function-call tokens.
    """
    lines = [
        "## Tool Use",
        "",
        "Your response must ALWAYS be a JSON object:",
        '  {"tool": "TOOL_NAME", "args": {ARGUMENTS}}',
        "",
        "To call a tool: use its name and required args.",
        'To reply with text: {"tool": "reply", "args": {"text": "your message"}}',
        "",
        "Available tools (* = required argument):",
        '  reply(text*): Reply with a plain-text message instead of calling a tool.',
    ]
    for t in tools:
        fn = t["function"]
        props = fn["parameters"].get("properties", {})
        required = set(fn["parameters"].get("required", []))
        args_str = ", ".join(
            f"{k}{'*' if k in required else '?'}"
            for k in props
        )
        # Keep description to first sentence so the block stays short
        desc = fn["description"].split(".")[0]
        lines.append(f"  {fn['name']}({args_str}): {desc}.")
    return "\n".join(lines)


def _normalize_for_manual_tools(
    messages: list[dict],
    tools: list[dict],
) -> list[dict]:
    """
    Prepare a message history for the manual tool-calling path:
      1. Inject the tool-description block into the system message.
      2. Convert role:assistant messages with native tool_calls to plain text.
      3. Convert role:tool messages (tool results) to role:user messages.

    The returned list contains only role:system / role:user / role:assistant
    messages, which any text-endpoint accepts.
    """
    tool_block = _format_tools_as_prompt(tools)
    result: list[dict] = []

    for msg in messages:
        role = msg.get("role")

        if role == "system":
            # Append tool descriptions to the system prompt
            existing = msg.get("content") or ""
            result.append({**msg, "content": existing + "\n\n" + tool_block})

        elif role == "assistant" and msg.get("tool_calls"):
            # Serialise native tool calls back to the text format the model
            # originally produced (or would produce in manual mode)
            parts = []
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                try:
                    args = json.loads(fn["arguments"])
                except (json.JSONDecodeError, KeyError):
                    args = {}
                parts.append(json.dumps({"tool": fn["name"], "args": args}))
            result.append({"role": "assistant", "content": "\n".join(parts)})

        elif role == "tool":
            # Tool results become user messages so the history remains valid
            result.append({
                "role": "user",
                "content": f"Tool result: {msg.get('content', '')}",
            })

        else:
            result.append(msg)

    # If no system message was present, prepend the tool block alone
    if not any(m.get("role") == "system" for m in result):
        result.insert(0, {"role": "system", "content": tool_block})

    return result


def _unwrap_reply_tool(tc: "ToolCall") -> "ToolCall":
    """
    The model uses tool='reply' to signal a plain-text response.
    Return it unchanged so the caller can detect it and route to text output.
    """
    return tc  # caller checks tc.name == "reply"


def _parse_manual_tool_call(text: str) -> "ToolCall | None":
    """
    Try to extract a manual tool call from model output.

    Accepts both exact JSON and JSON embedded in prose (the model occasionally
    wraps it in a sentence).  Returns None if no valid tool call is found.
    """
    import uuid

    def _from_obj(obj: dict) -> "ToolCall | None":
        if isinstance(obj, dict) and "tool" in obj:
            return ToolCall(
                id=str(uuid.uuid4()),
                name=str(obj["tool"]),
                arguments=obj.get("args") or {},
            )
        return None

    # 1. Direct parse
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        tc = _from_obj(obj)
        if tc:
            return tc
    except json.JSONDecodeError:
        pass

    # 2. Balanced-brace scan — handles nested objects (e.g. args: {"k": "v"}).
    # The old regex [^{}]* rejected any candidate containing braces, making
    # tool calls with object-valued args invisible to the extractor.
    for candidate in _extract_json_objects(text):
        try:
            obj = json.loads(candidate)
            tc = _from_obj(obj)
            if tc:
                return tc
        except json.JSONDecodeError:
            continue

    return None


def _extract_json_objects(text: str) -> list[str]:
    """Return all top-level {...} substrings from text, handling nesting."""
    out: list[str] = []
    depth = 0
    start: int | None = None
    for i, c in enumerate(text):
        if c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start:i + 1])
                start = None
    return out
