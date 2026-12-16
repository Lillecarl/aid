"""JSON schemas as OpenAI's strict structured output takes them (`strict: true`), on Chat Completions and Responses.

Measured 2026-12-28 on gpt-5.4-nano and gpt-4o-mini, the same on both. Refused with a 400: an object that is not
closed or leaves a property out of `required`, a node with no type, `oneOf`, `allOf`, `prefixItems`, `uniqueItems`, a
`$ref` with keywords beside it, and any `format` outside `FORMATS`. Taken: string lengths and patterns, numeric
bounds, `minItems`, `const`, `enum` with no type, `examples`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pydantic import JsonValue

FORMATS: Final = frozenset({"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid"})
INEXPRESSIBLE: Final = frozenset(
    {
        "prefixItems",
        "patternProperties",
        "propertyNames",
        "unevaluatedProperties",
        "dependentRequired",
        "dependentSchemas",
        "contains",
        "not",
        "if",
        "then",
        "else",
    }
)
"""Keywords whose meaning strict mode cannot hold: a schema with one is not sent as strict."""
TOLD: Final = ("uniqueItems", "format")
"""Refused keywords that move into the description, where the model may still follow them."""
DROPPED: Final = ("default", "discriminator")
"""Meaningless once every property is required and every `oneOf` is an `anyOf`."""


class _Inexpressible(Exception):
    pass


def strict_schema(schema: JsonValue) -> dict[str, JsonValue] | None:
    """`schema` for a strict request, or None when strict mode cannot express it: an open object (`dict[str, int]`,
    pydantic's `extra="allow"`), `Any`, a tuple. A property with a default becomes required, so the model states it."""
    if not isinstance(schema, dict):
        return None
    try:
        return _strict(schema)
    except _Inexpressible:
        return None


def is_open(schema: JsonValue) -> bool:
    """Whether some object in `schema` takes keys it does not name."""
    if isinstance(schema, list):
        return any(is_open(item) for item in schema)
    if not isinstance(schema, dict):
        return False
    if schema.get("type") == "object" and _takes_more(schema):
        return True
    return any(is_open(value) for value in schema.values())


def _takes_more(schema: dict[str, JsonValue]) -> bool:
    more = schema.get("additionalProperties")
    return more not in (None, False) or (more is None and "properties" not in schema)


def _strict(schema: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(schema, dict) or not INEXPRESSIBLE.isdisjoint(schema):
        raise _Inexpressible
    out = {key: value for key, value in schema.items() if key not in DROPPED}
    if isinstance(defs := out.get("$defs"), dict):
        out["$defs"] = {name: _strict(sub) for name, sub in defs.items()}
    if (ref := out.pop("$ref", None)) is not None:
        beside = [key for key in out if key != "$defs"]
        if not beside:
            return {**out, "$ref": ref}
        out["anyOf"] = [{"$ref": ref}]
    variants = out.pop("oneOf", None) or out.pop("allOf", None)
    if variants is not None:
        # Pydantic's `allOf` holds one schema; an intersection of more has no `anyOf`.
        if "anyOf" in out or not isinstance(variants, list) or ("allOf" in schema and len(variants) != 1):
            raise _Inexpressible
        out["anyOf"] = variants
    if isinstance(anyof := out.get("anyOf"), list):
        out["anyOf"] = [_strict(sub) for sub in anyof]
    elif out.keys().isdisjoint({"type", "enum", "const"}):
        raise _Inexpressible
    if out.get("type") == "object":
        if _takes_more(schema):
            raise _Inexpressible
        properties = out.get("properties")
        named = properties if isinstance(properties, dict) else {}
        out["properties"] = {name: _strict(sub) for name, sub in named.items()}
        out["required"] = [*named]
        out["additionalProperties"] = False
    if out.get("type") == "array":
        out["items"] = _strict(out.get("items"))
    told = {key: out.pop(key) for key in TOLD if key in out and out[key] not in FORMATS}
    if told:
        note = "{" + ", ".join(f"{key}: {value}" for key, value in told.items()) + "}"
        said = out.get("description")
        out["description"] = f"{said}\n\n{note}" if isinstance(said, str) else note
    return out
