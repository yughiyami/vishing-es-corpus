"""Minimal YAML-subset reader (standard library only).

Supported subset, enough for taxonomy.yaml:
  * nested block maps (indentation with spaces only)
  * block lists of scalars ("- item")
  * flow lists of scalars ("[a, b, \"c, d\"]")
  * scalars: double-quoted (JSON escapes), single-quoted, int, true/false, null/~, plain strings
  * full-line and trailing "# comments" (outside quotes)
Anything else raises YamlError. This is intentionally not a general YAML parser.
"""

import json
import re

__all__ = ["loads", "load", "YamlError"]


class YamlError(ValueError):
    pass


def _strip_comment(line):
    in_s = in_d = False
    i = 0
    while i < len(line):
        ch = line[i]
        if in_d:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_d = False
        elif in_s:
            if ch == "'":
                if line[i + 1:i + 2] == "'":
                    i += 1
                else:
                    in_s = False
        else:
            if ch == '"':
                in_d = True
            elif ch == "'":
                in_s = True
            elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
                return line[:i]
        i += 1
    return line


def _scalar(token):
    t = token.strip()
    if t == "":
        return None
    if t.startswith('"'):
        try:
            return json.loads(t)
        except json.JSONDecodeError as exc:
            raise YamlError("bad double-quoted scalar: %s" % t) from exc
    if t.startswith("'"):
        if not t.endswith("'") or len(t) < 2:
            raise YamlError("bad single-quoted scalar: %s" % t)
        return t[1:-1].replace("''", "'")
    if t in ("null", "~"):
        return None
    if t == "true":
        return True
    if t == "false":
        return False
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    if re.fullmatch(r"-?\d+\.\d+", t):
        return float(t)
    return t


def _split_flow(inner):
    items, buf = [], []
    in_s = in_d = False
    i = 0
    while i < len(inner):
        ch = inner[i]
        if in_d:
            buf.append(ch)
            if ch == "\\":
                i += 1
                buf.append(inner[i])
            elif ch == '"':
                in_d = False
        elif in_s:
            buf.append(ch)
            if ch == "'":
                in_s = False
        elif ch == '"':
            in_d = True
            buf.append(ch)
        elif ch == "'":
            in_s = True
            buf.append(ch)
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf)
    if tail.strip() or items:
        items.append(tail)
    return items


def _value(token):
    t = token.strip()
    if t.startswith("["):
        if not t.endswith("]"):
            raise YamlError("unterminated flow list: %s" % t)
        return [_scalar(x) for x in _split_flow(t[1:-1])]
    if t.startswith("{"):
        raise YamlError("flow maps are not supported")
    return _scalar(t)


def _tokenise(text):
    rows = []
    for no, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise YamlError("line %d: tabs are not allowed for indentation" % no)
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        rows.append((no, indent, line.strip()))
    return rows


def _split_key(content, no):
    m = re.match(r'^([^\s:"\'\[\]{}][^:]*?)\s*:(?:\s+(.*))?$', content)
    if not m:
        raise YamlError("line %d: expected 'key: value', got %r" % (no, content))
    return m.group(1), (m.group(2) or "")


def _parse_block(rows, pos, indent):
    no, ind, content = rows[pos]
    if ind != indent:
        raise YamlError("line %d: unexpected indentation" % no)
    if content.startswith("- ") or content == "-":
        out = []
        while pos < len(rows) and rows[pos][1] == indent and (
                rows[pos][2].startswith("- ") or rows[pos][2] == "-"):
            item = rows[pos][2][1:].strip()
            if re.match(r'^[^\s"\'\[]+:(\s|$)', item):
                raise YamlError("line %d: lists of maps are not supported" % rows[pos][0])
            out.append(_value(item))
            pos += 1
        if pos < len(rows) and rows[pos][1] > indent:
            raise YamlError("line %d: unexpected indentation" % rows[pos][0])
        return out, pos
    result = {}
    while pos < len(rows) and rows[pos][1] == indent:
        no, _, content = rows[pos]
        key, rest = _split_key(content, no)
        if key in result:
            raise YamlError("line %d: duplicate key %r" % (no, key))
        pos += 1
        if rest.strip():
            result[key] = _value(rest)
        elif pos < len(rows) and rows[pos][1] > indent:
            result[key], pos = _parse_block(rows, pos, rows[pos][1])
        else:
            result[key] = None
    if pos < len(rows) and rows[pos][1] > indent:
        raise YamlError("line %d: unexpected indentation" % rows[pos][0])
    return result, pos


def loads(text):
    rows = _tokenise(text)
    if not rows:
        return {}
    data, pos = _parse_block(rows, 0, rows[0][1])
    if pos != len(rows):
        raise YamlError("line %d: unexpected indentation" % rows[pos][0])
    return data


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return loads(fh.read())
