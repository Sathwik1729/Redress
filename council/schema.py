"""Minimal structural validation for agent output.

Not a JSON Schema implementation -- a small coercing validator, because the
failure mode that matters with a 3B model is not "field has the wrong type in an
interesting way", it is "the model wrapped JSON in prose", "it returned a string
where a list belongs", or "it invented a field and dropped a required one".

Every agent declares a Spec. Output that cannot be coerced into it is a failure,
and a failure is recorded as a failure -- never patched over with a plausible
default. That rule is the whole reason the predecessor project could emit a
confident paragraph about a case it had no data for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


class ValidationError(Exception):
    pass


class PlaceholderValue(ValidationError):
    """The model echoed the prompt's skeleton instead of answering.

    Distinct from a general validation error because the handling differs: an
    optional field falls back to its default, a required one is a real failure.
    """


@dataclass
class Field:
    name: str
    kind: str                      # str | num | bool | list | dict
    required: bool = True
    default: Any = None
    item_fields: list["Field"] = field(default_factory=list)
    max_items: int | None = None
    low: float | None = None
    high: float | None = None


@dataclass
class Spec:
    name: str
    fields: list[Field]


def _closers_for(fragment: str) -> str | None:
    """Brackets needed to close `fragment`, or None if it ends inside a string."""
    stack: list[str] = []
    in_string = escaped = False
    for char in fragment:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                return None
            stack.pop()
    if in_string:
        return None
    return "".join("}" if opener == "{" else "]" for opener in reversed(stack))


def repair_truncated(text: str) -> dict[str, Any] | None:
    """Salvage a response that was cut off by the token limit.

    A small model that echoes a long quotation into a field routinely runs out
    of budget mid-string. The prefix is still real content and the call still
    cost thirty seconds, so rather than discard it, walk back to the last point
    that can be closed cleanly and close it. Whatever was mid-write is lost;
    everything already complete survives.
    """
    start = text.find("{")
    if start < 0:
        return None
    body = text[start:]

    # Only positions just after a complete token can be safe cut points.
    cuts = [i + 1 for i, ch in enumerate(body) if ch in "}]\"0123456789truefals"]
    for cut in reversed(cuts):
        fragment = body[:cut].rstrip().rstrip(",")
        closers = _closers_for(fragment)
        if not closers:
            continue
        try:
            parsed = json.loads(fragment + closers)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed:
            return parsed
    return None


def extract_json(text: str) -> dict[str, Any]:
    """Recover a JSON object from model output.

    Tried in order: the whole string, a fenced block, the widest brace-balanced
    span, and finally a truncation repair. Small models emit all of these shapes,
    usually with a preamble.
    """
    if not text:
        raise ValidationError("empty response")

    candidates = [text.strip()]

    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())

    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}

    repaired = repair_truncated(text)
    if repaired is not None:
        return repaired

    raise ValidationError(f"no JSON object found in {text[:160]!r}")


# The prompt shows a JSON skeleton because it measurably improves small-model
# compliance, but the model sometimes copies a placeholder back verbatim and
# "..." then renders into the brief as if it were a finding. Treat these as
# absent: an optional field falls back to its default, a required one fails
# validation and triggers the retry.
PLACEHOLDER_RE = re.compile(r"^(?:[.…\-_\s]*|<[^>]*>|n/?a|none|null|tbd)$", re.IGNORECASE)


def _coerce(value: Any, spec: Field) -> Any:
    if spec.kind == "str":
        if isinstance(value, (int, float, bool)):
            return str(value)
        if not isinstance(value, str):
            raise ValidationError(f"{spec.name}: expected string, got {type(value).__name__}")
        cleaned = " ".join(value.split())
        if PLACEHOLDER_RE.match(cleaned):
            raise PlaceholderValue(f"{spec.name}: placeholder value {cleaned!r}")
        return cleaned

    if spec.kind == "num":
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValidationError(f"{spec.name}: expected number, got {value!r}")
        if spec.low is not None:
            number = max(spec.low, number)
        if spec.high is not None:
            number = min(spec.high, number)
        return number

    if spec.kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(value)

    if spec.kind == "list":
        if value is None:
            raise ValidationError(f"{spec.name}: expected list, got null")
        # A model asked for a list of one thing often returns the thing.
        items = value if isinstance(value, list) else [value]
        if spec.item_fields:
            out = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    out.append(validate_object(item, spec.item_fields))
                except ValidationError:
                    # Drop the malformed element, keep the rest. A partially
                    # readable list is still evidence; a discarded one is not.
                    continue
            items = out
        else:
            items = [i for i in items if i not in (None, "")]
        return items[: spec.max_items] if spec.max_items else items

    if spec.kind == "dict":
        if not isinstance(value, dict):
            raise ValidationError(f"{spec.name}: expected object")
        return value

    raise ValidationError(f"{spec.name}: unknown kind {spec.kind}")


def validate_object(payload: dict[str, Any], fields: list[Field]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in fields:
        if spec.name in payload and payload[spec.name] is not None:
            try:
                out[spec.name] = _coerce(payload[spec.name], spec)
                continue
            except PlaceholderValue:
                # Echoed skeleton: treat as if the field were absent.
                pass
        if spec.required:
            raise ValidationError(f"missing required field {spec.name!r}")
        out[spec.name] = spec.default
    return out


def validate(text: str, spec: Spec) -> dict[str, Any]:
    return validate_object(extract_json(text), spec.fields)


def describe(spec: Spec) -> str:
    """Render the spec as a JSON skeleton for the prompt.

    Showing the shape rather than describing it in prose measurably improves
    small-model compliance.
    """
    def render(fields: list[Field]) -> str:
        parts = []
        for f in fields:
            if f.kind == "list" and f.item_fields:
                parts.append(f'"{f.name}": [{{{render(f.item_fields)}}}]')
            elif f.kind == "list":
                parts.append(f'"{f.name}": ["<text>"]')
            elif f.kind == "num":
                bounds = ""
                if f.low is not None and f.high is not None:
                    bounds = f" /* {f.low}-{f.high} */"
                parts.append(f'"{f.name}": 0{bounds}')
            elif f.kind == "bool":
                parts.append(f'"{f.name}": true')
            else:
                parts.append(f'"{f.name}": "<text>"')
        return ", ".join(parts)

    return "{" + render(spec.fields) + "}"
