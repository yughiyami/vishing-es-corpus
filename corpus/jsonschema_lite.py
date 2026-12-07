"""Tiny JSON Schema validator (standard library only).

Implements the subset used by schema/dialogue.schema.json: type (string or list), enum, const,
required, properties, additionalProperties (bool), items, minItems, maxItems, minLength, pattern,
minimum, maximum, uniqueItems, allOf, not, if/then/else. Returns a list of error strings
("$.path: message"); an empty list means valid. Unknown keywords are ignored.
"""

import json
import re

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def _canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _validate(value, schema, path, errs):
    if schema is True or schema is None:
        return
    if schema is False:
        errs.append("%s: schema is false" % path)
        return
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](value) for t in types):
            errs.append("%s: expected type %s, got %s" % (path, "|".join(types), type(value).__name__))
            return
    if "enum" in schema and not any(_canon(value) == _canon(e) for e in schema["enum"]):
        errs.append("%s: %r is not one of %s" % (path, value, schema["enum"]))
    if "const" in schema and _canon(value) != _canon(schema["const"]):
        errs.append("%s: expected const %r" % (path, schema["const"]))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append("%s: shorter than minLength %d" % (path, schema["minLength"]))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append("%s: does not match pattern %s" % (path, schema["pattern"]))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append("%s: below minimum %s" % (path, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errs.append("%s: above maximum %s" % (path, schema["maximum"]))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append("%s: fewer than %d items" % (path, schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append("%s: more than %d items" % (path, schema["maxItems"]))
        if schema.get("uniqueItems") and len({_canon(v) for v in value}) != len(value):
            errs.append("%s: items are not unique" % path)
        if "items" in schema:
            for i, item in enumerate(value):
                _validate(item, schema["items"], "%s[%d]" % (path, i), errs)
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errs.append("%s: missing required property %r" % (path, key))
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                _validate(value[key], sub, "%s.%s" % (path, key), errs)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errs.append("%s: unexpected property %r" % (path, key))
    for sub in schema.get("allOf", []):
        _validate(value, sub, path, errs)
    if "not" in schema:
        probe = []
        _validate(value, schema["not"], path, probe)
        if not probe:
            errs.append("%s: matches a forbidden schema" % path)
    if "if" in schema:
        probe = []
        _validate(value, schema["if"], path, probe)
        branch = schema.get("then") if not probe else schema.get("else")
        if branch is not None:
            _validate(value, branch, path, errs)


def validate(value, schema):
    errs = []
    _validate(value, schema, "$", errs)
    return errs
