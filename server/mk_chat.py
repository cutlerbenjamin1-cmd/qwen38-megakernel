"""The chat request and reply: message normalizing, parameter checks, tool-call and output parsing."""
import json
import math
import re
import secrets
import uuid

from mk_errors import BadRequest
from mk_limits import JSON_DEPTH, MAX_STOP, MAX_STOP_LEN
from mk_media import VIDEO_PARTS, image_bytes, video_bytes

MEDIA_MARKER = "<__media__>"  # llama-server's (mtmd_default_marker)
SURROGATE = re.compile("[\ud800-\udfff]")  # (in parsed JSON a lone one: json.loads makes a pair one character)
# a surrogate in JSON text held in a string (tool-call arguments): itself, or its escape, which the body's replacement
# took for text and json.loads makes a lone one of
SURROGATE_TEXT = re.compile(r"\\u[dD][89a-fA-F]|[\ud800-\udfff]")


def replace_surrogates(value):
    """(value, n): a JSON value as json.loads made it, with each lone UTF-16 surrogate in its strings and keys replaced
    by U+FFFD, n of them. Lists and dicts are changed in place (one whose keys change is refilled in its order; two
    keys that become one keep the last value, as json.loads does), so the value is not held twice; depth first with a
    stack of iterators: no recursion, however deep it is nested"""
    if isinstance(value, str):
        return SURROGATE.subn("\ufffd", value)
    if not isinstance(value, (dict, list)):
        return value, 0
    n, sub, search, stack = 0, SURROGATE.subn, SURROGATE.search, []

    def enter(c):
        nonlocal n
        if type(c) is dict:
            if any(map(search, c)):
                items = list(c.items())
                c.clear()
                for k, v in items:
                    k, m = sub("\ufffd", k)
                    n += m
                    c[k] = v
            stack.append((c, iter(c.items())))
        else:
            stack.append((c, enumerate(c)))
    enter(value)
    while stack:
        node, it = stack[-1]
        for k, v in it:
            t = type(v)
            if t is str:
                if search(v):
                    node[k], m = sub("\ufffd", v)
                    n += m
            elif (t is list or t is dict) and v:
                enter(v)  # (its parent's iterator goes on where it stopped)
                break
        else:
            stack.pop()
    return value, n


def nested_deeper(value, limit):
    """whether a value as json.loads made it has more than limit levels of arrays / objects (the outermost one is the
    first); no recursion"""
    if type(value) is not dict and type(value) is not list:
        return False
    stack = [iter(value.values() if type(value) is dict else value)]
    while stack:
        for v in stack[-1]:
            t = type(v)
            if t is dict or t is list:
                if len(stack) >= limit:
                    return True
                stack.append(iter(v.values() if t is dict else v))
                break
        else:
            stack.pop()
    return False


def brackets_over(text, n):
    """text (str, bytes or bytearray) holds more than n of '[' and '{' in all, counted up to n + 1 with find, which
    jumps from one to the next (memchr): count() steps through every character, ~1 ms per MiB with the GIL held, also
    on a base64 image body that has a handful"""
    seen = 0
    for c in (b"[", b"{") if isinstance(text, (bytes, bytearray)) else ("[", "{"):
        i = text.find(c)
        while i >= 0:
            seen += 1
            if seen > n:
                return True
            i = text.find(c, i + 1)
    return False


def json_loads(text, **kw):
    """json.loads with at most JSON_DEPTH levels of nesting on every Python: ValueError for text that is not JSON (or
    not UTF-8), holds an integer past the digit limit or is nested deeper"""
    try:
        v = json.loads(text, **kw)
    except RecursionError:
        raise ValueError(f"JSON nested deeper than {JSON_DEPTH} levels") from None
    if brackets_over(text, JSON_DEPTH) and nested_deeper(v, JSON_DEPTH):  # (no more levels than brackets)
        raise ValueError(f"JSON nested deeper than {JSON_DEPTH} levels")
    return v


def request_marker():
    """a request's own media marker, which no text of the request can hold (text that reads MEDIA_MARKER stays text);
    private-use characters at its ends, so no control-text edge or trim reaches into it"""
    return f"\U000F0000{secrets.token_hex(16)}\U000F0000"


def normalize_messages(messages, media=None, notes=None, marker=MEDIA_MARKER):
    """media (a list: the server has a vision encoder): image_url parts and video parts (input_video / video_url)
    become marker and their file bytes are appended to media in order (videos as VideoBytes). A part list is
    flattened to one string as llama-server does (text parts joined by newlines, no newline next to an image or
    video), so the prompt around each is llama-server's; text parts are not run together. notes: gets (key, message)
    for what was converted (the console's one-time warnings)"""
    notes = [] if notes is None else notes
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise BadRequest("messages: each message must be an object")
        m = dict(m)
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise BadRequest("messages: each content part must be an object")
                if part.get("type") not in (None, "text", "image_url", *VIDEO_PARTS):
                    raise BadRequest(f"unsupported content part type {part.get('type')!r} (text, image_url, "
                                     f"input_video and video_url only)")
            kinds = {p.get("type") for p in content}
            if kinds & {"image_url", *VIDEO_PARTS} and media is None:
                what = "image" if "image_url" in kinds else "video"
                raise BadRequest(f"{what} input is not supported: start the server with --mmproj")
            # (pieces joined once: str += per part is quadratic on Windows, ~28 s for 4M parts)
            pieces, any_text, after_media = [], False, False
            for part in content:
                if part.get("type") in VIDEO_PARTS:
                    media.append(video_bytes(part))
                    pieces.append(marker)
                    any_text, after_media = True, True
                elif part.get("type") == "image_url":
                    iu = part.get("image_url")
                    media.append(image_bytes(iu.get("url") if isinstance(iu, dict) else iu))
                    pieces.append(marker)
                    any_text, after_media = True, True
                else:
                    if not after_media and any_text:
                        pieces.append("\n")
                    t = str(part.get("text") or "")
                    pieces.append(t)
                    any_text, after_media = any_text or bool(t), False
            m["content"] = "".join(pieces)
        if content is None:
            m["content"] = ""
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            if not isinstance(m["tool_calls"], list):
                raise BadRequest("messages: tool_calls must be an array")
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict) or not isinstance(tc.get("function") or {}, dict):
                    raise BadRequest("messages: each of tool_calls must be an object, with an object as its function")
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                if fn.get("name") is not None and not isinstance(fn["name"], str):  # (none: the template's own 400)
                    raise BadRequest("messages: a tool call's function name must be a string")
                args = given = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json_loads(args, parse_float=_float_or_text) if args.strip() else {}
                    except ValueError:  # (not JSON, an integer past the digit limit, nested past JSON_DEPTH)
                        args = None
                    if SURROGATE_TEXT.search(given):  # (a lone one has no UTF-8 form: the tokenizer would fail)
                        args = replace_surrogates(args)[0]
                if not isinstance(args, dict) and given is not None:
                    notes.append(("tool-call-arguments", f"a tool call's arguments in a request's history are not a JSON "
                                  f"object ({str(given)[:40]!r}...): the call is rendered without arguments"))
                fn["arguments"] = args if isinstance(args, dict) else {}
                tc["function"] = fn
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


# Qwen's XML tool calls: <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>.
# A call counts only with both closing tags: one cut by max_tokens (or left open) is not a call. A <tool_call> may hold
# several <function=NAME>...</function>, each a call: </function> and the head of the next one, whatever its NAME, end one
# too. A value runs to the first </parameter> that more of the call follows (ToolCallParser._ends), so it may hold any
# other markup, <tool_call> and </parameter> included.
TOOL_OPEN = "<tool_call>"
VALUE_END = "</parameter>"
# what may follow, after blanks, a </parameter> that ends its value (""), and the tags there that do not decide it yet (a
# </parameter> again: what follows that one decides)
AFTER_VALUE = {"": ("</function>", "<parameter=", "</tool_call>", TOOL_OPEN, VALUE_END),
               "</function>": ("</tool_call>", TOOL_OPEN, "<function="), "</tool_call>": (TOOL_OPEN,),
               TOOL_OPEN: ("<function=",)}
NEXT_HEAD = "</function><function="  # (ToolCallParser._ends: the second of these tags, right after the first)
# the tags around a call, read a piece at a time (ToolCallParser): <tool_call>\s*<function=NAME>, <parameter=NAME>,
# </function>\s*</tool_call>, </function>\s*<function=NAME>, NAME one or more characters up to the first > (a newline
# first: not a tag)
NAME_END_RE = re.compile(r"[>\n]")
SPACE_RE = re.compile(r"\s*")
CALL_HEAD_RE = re.compile(r"<tool_call>(?=\s*<function=([^>\n]+)>)")
# in a value: a closing tag, blanks, then the head of a parameter or function
OWN_TAGS_RE = re.compile(r"</parameter>\s*<(?:parameter|function)=|</function>\s*<function=")


def read_head(t, j, k=0):
    """the rest of a call's head, blanks and <function=NAME>, in t from the end of its <tool_call>, or of the </function>
    before it (j): (NAME, where the head ends); (None, (j, k)) while it may still complete, to go on from with more text;
    (None, None): not a call"""
    j = SPACE_RE.match(t, j).end()
    if t.startswith("<function=", j):
        e = NAME_END_RE.search(t, max(k, j + 10))
        if e is None:
            return None, (j, len(t))
        if e.group() == ">" and e.start() > j + 10:
            return t[j + 10:e.start()].strip(), e.end()
    elif len(t) - j < 10 and "<function=".startswith(t[j:]):
        return None, (j, 0)
    return None, None


# A parameter's value is typed by the JSON types its schema allows, as llama.cpp's qwen3-coder parser types it
# (common/parsers/qwen3-coder.cpp, the types from common/json-schema.cpp's value_types): one bit per type
T_NULL, T_BOOL, T_NUMBER, T_INT, T_STRING, T_ARRAY, T_OBJECT = (1 << i for i in range(7))
T_ANY = (1 << 7) - 1
SCHEMA_TYPES = {"null": T_NULL, "boolean": T_BOOL, "number": T_NUMBER | T_INT, "integer": T_INT, "string": T_STRING,
                "array": T_ARRAY, "object": T_OBJECT}
STRING_FORMATS = {"date", "time", "date-time", "uuid", "uuid1", "uuid2", "uuid3", "uuid4", "uuid5"}
SCHEMA_DEPTH = 128  # (llama.cpp's COMMON_RECURSIVE_LIMIT)
SCHEMA_NODES = 4096  # schema nodes read for one parameter's types, at most (shared $refs are read again each time)
# the types a value that may be a string is tried as, by its first character (an object, an array, a number, true /
# false, null; a JSON string is not one of them: its quotes stay in the text)
FIRST_TYPES = {"{": T_OBJECT, "[": T_ARRAY, "t": T_BOOL, "f": T_BOOL, "n": T_NULL,
               **{c: T_NUMBER | T_INT for c in "-0123456789"}}


class Unsupported(Exception):
    """a schema llama.cpp's builder refuses"""


def _value_types(v):
    """the types of a JSON value (a const or enum value), as llama.cpp's json_type"""
    if v is None:
        return T_NULL
    if isinstance(v, bool):
        return T_BOOL
    if isinstance(v, int):
        return T_INT
    if isinstance(v, float):
        return T_NUMBER
    if isinstance(v, str):
        return T_STRING
    return T_ARRAY if isinstance(v, list) else T_OBJECT


def _schema_types(s, root, refs, depth, left):
    """the types schema s allows, in the order llama.cpp's builder reads its keywords: $ref, oneOf / anyOf (their
    union), a type list (each type with the rest of the schema), const, enum, then the type, and without one the
    keywords that imply it. refs: the $refs being read (one again is a cycle: no type); left: [nodes still allowed]"""
    left[0] -= 1
    if depth > SCHEMA_DEPTH or left[0] < 0 or not isinstance(s, dict):
        raise Unsupported
    if "$ref" in s:
        ref = s["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):  # (references into the same document only)
            raise Unsupported
        if ref in refs:
            return 0
        target = root
        for sel in ref[2:].split("/"):
            if isinstance(target, dict) and sel in target:
                target = target[sel]
            elif isinstance(target, list) and re.fullmatch("[0-9]{1,9}", sel) and int(sel) < len(target):
                target = target[int(sel)]
            else:
                raise Unsupported
        return _schema_types(target, root, refs | {ref}, depth + 1, left)
    for key in ("oneOf", "anyOf"):
        if key in s:
            alts = s[key]
            if not isinstance(alts, list) or not alts:
                raise Unsupported
            bits = 0
            for a in alts:
                bits |= _schema_types(a, root, refs, depth + 1, left)
            return bits
    typ = s.get("type")
    if isinstance(typ, list):
        if not typ:
            raise Unsupported
        bits = 0
        for t in typ:
            bits |= _schema_types({**s, "type": t}, root, refs, depth + 1, left)
        return bits
    if "const" in s:
        return _value_types(s["const"])
    if "enum" in s:
        if not isinstance(s["enum"], list) or not s["enum"]:
            raise Unsupported
        bits = 0
        for v in s["enum"]:
            bits |= _value_types(v)
        return bits
    if typ is not None and not isinstance(typ, str):
        raise Unsupported
    props = "properties" in s or ("additionalProperties" in s and s["additionalProperties"] is not True)
    if "allOf" in s and (typ == "string" or not props and (not typ or typ == "object")):  # (the intersection)
        if not isinstance(s["allOf"], list) or not s["allOf"]:
            raise Unsupported
        bits = T_ANY
        for a in s["allOf"]:
            bits &= _schema_types(a, root, refs, depth + 1, left)
        return bits
    if typ:
        if typ not in SCHEMA_TYPES:
            raise Unsupported
        return SCHEMA_TYPES[typ]
    if props:
        return T_OBJECT
    if "items" in s or "prefixItems" in s:
        return T_ARRAY
    if "pattern" in s or "minLength" in s or "maxLength" in s:
        return T_STRING
    if "format" in s:
        if not isinstance(s["format"], str):
            raise Unsupported
        if s["format"] in STRING_FORMATS:
            return T_STRING
    return T_ANY


def schema_types(schema, root):
    """the JSON types a tool parameter's schema allows (T_* bits) in its tool's parameters (root, for $refs); a
    schema llama.cpp's builder refuses, or one past SCHEMA_DEPTH / SCHEMA_NODES: any type, as without a schema"""
    try:
        return _schema_types(schema, root, frozenset(), 0, [SCHEMA_NODES])
    except (Unsupported, RecursionError):
        return T_ANY


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")  # (json.loads takes NaN and Infinity; JSON, and llama.cpp, do not)


def _finite(text):
    """a JSON number's value; one past a float's range (1e400: inf to float()) would be written back as Infinity"""
    v = float(text)
    if math.isinf(v):
        raise ValueError(f"{text[:40]} is past a float's range")
    return v


def _float_or_text(text):
    """a number in the arguments of a request's earlier tool call: past a float's range (1e400) its text, as the model wrote
    it and as a reply returns it (a float would render as Infinity)"""
    try:
        return _finite(text)
    except ValueError:
        return text


class ToolCallParser:
    """Qwen's tool calls in the generated text (from its first <tool_call>), parsed as the text arrives. `calls`: the
    complete calls in OpenAI's shape. With events, feed() also returns each call as it is generated: ("start", index,
    id, name) once its function name is complete, then ("args", index, fragment) pieces of its arguments' JSON text: a
    string parameter's value as it is generated (JSON-escaped), any other value whole at its end (it is decoded as JSON
    there), the closing brace once the call is complete, so the arguments become valid JSON only then. A complete call's
    fragments add up to its arguments byte for byte (a parameter given twice: both values are sent, the arguments hold
    the last one, as a JSON parser reads the sent text). A value is typed by the JSON types its schema allows
    (schema_types; a parameter without one, or not in the schema: any type), as llama.cpp's qwen3-coder parser: without
    string, JSON (the text itself when it is not JSON); only string, the text; string and others, JSON when the whole
    value is one of the others (an object, an array, a number, true / false, null), else the text, decided at the
    value's end unless its first character already rules the others out.
    one (parallel_tool_calls false): no call is started in the stream after a complete one. A call that follows another in
    its <tool_call>, to a function that is not one of tools, is sent whole once it is complete. Decisions do not depend
    on how the text is split into pieces: a tag that may still be completing waits for more text."""

    def __init__(self, tools, events=False, one=False):
        self.schemas = {}  # a tool's (parameter schemas, its parameters schema: the root of their $refs)
        for t in tools or []:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            params = fn.get("parameters") if isinstance(fn, dict) else None
            props = params.get("properties") if isinstance(params, dict) else None
            props = props if isinstance(props, dict) else {}
            self.schemas[fn.get("name") if isinstance(fn, dict) else None] = props, params
        self.types = {}  # (tool, parameter): its types (schema_types), read when a call first has the parameter
        self.events, self.one = events, one
        self.text, self.pos, self.state = "", 0, "seek"
        self.calls = []
        self.spans = []  # (start, end) of each complete call in text
        self.end = 0  # where the last complete call ends in text
        self.started = 0  # calls started in the stream
        self.open = []  # where the calls started in the stream that did not complete begin
        self.loose = []  # where those that did not complete and follow another one in its <tool_call> begin
        self.extra = {}  # a complete call's id: its parameters whose value more than one </parameter> followed
        self.left = None  # where the first <tool_call> is that left the call before it open
        # calls the reply would carry that were started (their function name read) and never completed: left open at
        # the end, or a new <tool_call> before their closing tags
        self.broken = 0
        self.cur = None  # the call being read
        # how far a tag that may still be completing was read, so that the next piece scans only its new text: at a
        # <tool_call> (head), (the end of the blanks after it so far, the end of the function name so far or 0); in a
        # call (between), (where the tag starts, the tag, the end of its name so far, at a </function> the same as head)
        self.head = self.wait = None
        # at a </parameter> whose following text is still to decide whether it ends the value: (the last tag read after
        # it, "" for none, where that tag ends, how far the text was read)
        self.after = None

    def feed(self, text, final=False):
        """the stream events of text (all of them by the final call)"""
        # (appended through a local holding the only reference, which CPython grows in place: `self.text += text` copies
        # the whole text every time, quadratic in a long call's length)
        t, self.text = self.text, ""
        t += text
        self.text = t
        out = []
        step = {"seek": self._seek, "head": self._head, "between": self._between, "value": self._value}
        while self.state != "done" and step[self.state](final, out):
            pass
        if final:
            self.state = "done"
        return out

    def unparsed(self, streamed=False):
        """the tool-call markup after the last complete call that is not a call itself (cut by max_tokens, left open or
        malformed), from its <tool_call>, or its <function=NAME> behind a call in the same one, to the end; empty if there
        is none. streamed: only the part before a call that was started in the stream (the client has that one as a call
        already)"""
        u = self._rest()
        if u < 0:
            return ""
        cut = min((s for s in self.open if s >= u), default=len(self.text)) if streamed else len(self.text)
        return self.text[u:cut]

    def stray(self):
        """the text no reply carries: what lies outside the complete calls before the unparsed markup (between the calls,
        after the last one), whitespace-only stretches aside"""
        u = self._rest()
        bits, pos = [], 0
        for s, e in self.spans:
            bits.append(self.text[pos:s])
            pos = e
        bits.append(self.text[pos:u if u >= 0 else len(self.text)])
        return [b.strip() for b in bits if b.strip()]

    def _rest(self):
        """where the markup after the last complete call begins, -1: there is none"""
        u = self.text.find(TOOL_OPEN, self.end)
        return min([s for s in self.loose if s >= self.end] + [u] * (u >= 0), default=-1)

    def _seek(self, final, out):
        i = self.text.find(TOOL_OPEN, self.pos)
        if i < 0:
            self.pos = max(self.pos, len(self.text) - len(TOOL_OPEN) + 1)
            return False
        self.start, self.pos, self.state, self.head = i, i, "head", (i + len(TOOL_OPEN), 0)
        return True

    def _head(self, final, out):
        """at a <tool_call>: a call when blanks and <function=NAME> follow"""
        name, end = read_head(self.text, *self.head)
        if name is None and end and not final:
            self.head = end
            return False  # (it may still become a call)
        self.head = None
        if name is None:
            self.pos, self.state = self.start + len(TOOL_OPEN), "seek"  # (not a call)
            return True
        self._begin(self.start, name, end, out)
        return True

    def _begin(self, start, name, end, out, hold=False):
        """a call to `name` begins at start, its head ends at end. hold: its events go out once it is complete (it counts
        as started then; one that never completes is text to the stream too)"""
        self.cur = c = {"start": start, "name": name, "id": "call_" + uuid.uuid4().hex[:24], "args": {}, "n": 0,
                        "index": None, "carried": not (self.one and self.calls), "extra": [], "held": [] if hold else None}
        if self.events and c["carried"]:
            c["index"] = self.started
            self.started += not hold
            (c["held"] if hold else out).append(("start", c["index"], c["id"], name))
        self.pos, self.state = end, "between"

    def _complete(self, end, out):
        """the call being read is complete, its closing tags end at end"""
        c = self.cur
        self._arg("}" if c["n"] else "{}", out)
        if c["held"]:
            out += c["held"]
            self.started += 1
        self.calls.append({"id": c["id"], "type": "function", "function": {
            "name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}})
        self.spans.append((c["start"], end))
        if c["extra"]:
            self.extra[c["id"]] = c["extra"]
        self.cur, self.end, self.pos, self.state = None, end, end, "seek"

    def _offered(self, name):
        return not self.schemas or name in self.schemas

    def _between(self, final, out):
        """after the function name or a parameter: the next parameter, the closing tags, or </function> and the next call's
        head (other text is skipped, a new <tool_call> makes this one not a call)"""
        t, c, w = self.text, self.cur, self.wait
        if w is not None and w[0] == self.pos:  # (the tag the last piece waited at: still the nearest)
            j, tag, k = w
        else:
            hits = [(j, tag) for tag in ("<parameter=", "</function>", TOOL_OPEN)
                    for j in (t.find(tag, self.pos),) if j >= 0]
            if not hits:
                if final:
                    return self._drop()  # (left open)
                self.pos = max(self.pos, len(t) - 10)
                return False
            (j, tag), k = min(hits), None
        self.wait = None
        if tag == TOOL_OPEN:  # (a new call before this one's closing tags: this one was left open)
            self._drop()
            self.left = j if self.left is None else self.left
            self.pos, self.state = j, "seek"
            return True
        if tag == "</function>":  # (then blanks and </tool_call>, or the next call's head: the call's end)
            k, n = (j + 11, 0) if k is None else k
            k = SPACE_RE.match(t, k).end()
            if t.startswith("</tool_call>", k):
                self._complete(k + len("</tool_call>"), out)
                return True
            name, end = read_head(t, k, n)
            if name is not None:  # (to a function that was not offered: held, as one before the first call)
                self._complete(j + 11, out)
                self._begin(k, name, end, out, not self._offered(name))
                return True
            if end is None and len(t) - k < 12 and "</tool_call>".startswith(t[k:]):
                end = k, 0
            if end and not final:
                self.pos, self.wait = j, (j, tag, end)
                return False
            self.pos = j + 11
            return True
        e = NAME_END_RE.search(t, j + 11 if k is None else k)  # (<parameter=NAME>)
        if e is None or e.group() != ">" or e.start() == j + 11:
            if e is None and not final:  # (a name that may still be completing)
                self.pos, self.wait = j, (j, tag, len(t))
                return False
            self.pos = j + 11
            return True
        vs = e.end()
        if vs == len(t):  # (a newline right after the tag is not part of the value)
            if final:
                return self._drop()
            self.pos, self.wait = j, (j, tag, e.start())
            return False
        vs += t[vs] == "\n"
        key = t[j + 11:e.start()].strip()
        types = self.types.get((c["name"], key))
        if types is None:
            props, root = self.schemas.get(c["name"], ({}, None))
            types = self.types[c["name"], key] = schema_types(props[key], root) if key in props else T_ANY
        # kind: string (streamed as it comes), json (whole at its end), None (string or json: decided by the value)
        kind = "json" if not types & T_STRING else "string" if types == T_STRING else None
        c.update(key=key, vstart=vs, vscan=vs, vsent=vs, types=types, kind=kind)
        self.state = "value"
        return True

    @staticmethod
    def _json(text, strict):
        """(True, the value) when text is JSON (strict: of one of the types `strict`, with no whitespace around it, as
        llama.cpp tries a value that may be a string), else (False, None)"""
        try:
            v = json_loads(text, parse_constant=_no_constant, parse_float=_finite)
        except ValueError:  # (not JSON, a number past the digit limit or a float's range, nested past JSON_DEPTH)
            return False, None
        if strict:  # (a number is one for an integer type too, as llama.cpp's json_number; a JSON string is not tried)
            got = _value_types(v)
            got = T_NUMBER | T_INT if got & (T_NUMBER | T_INT) else 0 if got == T_STRING else got
            if not got & strict or text != text.strip(" \t\n\r"):
                return False, None
        return True, v

    def _ends(self):
        """whether the </parameter> at hand (self.after) ends its value. True: </function></tool_call>, a <parameter=NAME>
        (any NAME: one the schema does not list is the model's own parameter, which the client can refuse; read as the
        value's text it would change the argument before it), </function> and the head of the next call in the same
        <tool_call> (any NAME too), or the head of a new <tool_call>, to an offered function, follows it (that one, also
        after one closing tag of this call, leaves this call open: _between drops it), also with more </parameter>s
        before it (cur["vend"]: where the last of those in a row ends). False: anything else does, they are the value's
        text. None: the text so far may still become one of those"""
        t, (tag, start, j) = self.text, self.after
        while tag in AFTER_VALUE:
            j = SPACE_RE.match(t, j).end()
            new = next((x for x in AFTER_VALUE[tag] if t.startswith(x, j)), None)
            if new is None:
                self.after = tag, start, j
                return None if len(t) - j < 12 and any(x.startswith(t[j:]) for x in AFTER_VALUE[tag]) else False
            if tag == "</function>" and new == "</tool_call>":
                return True
            # (NEXT_HEAD: a <function= in the same <tool_call>)
            tag, start = NEXT_HEAD if tag == "</function>" and new == "<function=" else new, j + len(new)
            j = start
            if new == VALUE_END:
                tag, self.cur["vend"] = "", start
        e = NAME_END_RE.search(t, j)
        if e is None:
            self.after = tag, start, len(t)
            return None
        if e.group() != ">" or e.start() == start:
            return False
        return tag in ("<parameter=", NEXT_HEAD) or self._offered(t[start:e.start()].strip())

    def _value(self, final, out):
        t, c = self.text, self.cur
        k = t.find(VALUE_END, c["vscan"])
        if k < 0:
            if final:  # (a stream gets the string's text to the end, the call stays incomplete)
                self._send_value(len(t), False, out)
                return self._drop()
            c["vscan"] = max(c["vstart"], len(t) - 11)
            self._send_value(max(c["vstart"], len(t) - 12), False, out)  # (a newline and the closing tag may follow)
            return False
        after = k + len(VALUE_END)
        if self.after is None:
            self.after, c["vend"] = ("", after, after), after
        ends = self._ends()
        end = k - 1 if k > c["vstart"] and t[k - 1] == "\n" else k
        if ends is None and not final:
            c["vscan"] = k
            self._send_value(end, False, out)
            return False
        self.after = None
        if ends is False:  # (what follows the last of several in a row decides for all of them)
            c["vscan"] = c["vend"]
            return True
        # (undecided at the end of the text: the reply was cut after the value, which ends here; the call stays open)
        self._send_value(end, True, out)
        if c["vend"] > after and c["key"] not in c["extra"]:
            c["extra"].append(c["key"])
        self.pos, self.state = c["vend"], "between"
        return True

    def _send_value(self, upto, done, out):
        """the value's text up to `upto` (done: its end): a string's as it comes, another value's at its end"""
        t, c = self.text, self.cur
        if c["kind"] is None:  # (a string or another type: a first character none of the others starts is a string)
            head = t[c["vstart"]:upto][:1]
            if not head and not done:
                return
            c["kind"] = "union" if FIRST_TYPES.get(head, 0) & c["types"] else "string"
        key = json.dumps(c["key"], ensure_ascii=False)
        if c["kind"] == "string":
            if c["vsent"] == c["vstart"] and not c.get("opened"):
                c["opened"] = True
                self._arg((", " if c["n"] else "{") + key + ': "', out)
                c["n"] += 1
            if upto > c["vsent"]:
                self._arg(json.dumps(t[c["vsent"]:upto], ensure_ascii=False)[1:-1], out)
                c["vsent"] = upto
            if done:
                self._arg('"', out)
                c["args"][c["key"]] = t[c["vstart"]:upto]
                c["opened"] = False
            return
        if not done:
            return
        val = t[c["vstart"]:upto]
        ok, parsed = self._json(val, c["types"] & ~T_STRING if c["kind"] == "union" else 0)
        if ok:  # (else the text itself)
            val = parsed
            # (the model wrote a lone surrogate's escape: U+FFFD, as in a request; the stream's events need UTF-8)
            if SURROGATE_TEXT.search(t, c["vstart"], upto):
                val = replace_surrogates(val)[0]
        self._arg((", " if c["n"] else "{") + key + ": " + json.dumps(val, ensure_ascii=False), out)
        c["n"] += 1
        c["args"][c["key"]] = val

    def _arg(self, frag, out):
        c = self.cur
        if c["index"] is not None:
            (out if c["held"] is None else c["held"]).append(("args", c["index"], frag))

    def _drop(self):
        """the call being read is not a call: a new <tool_call> before its closing tags, or (returns False: the end)
        left open at the end of the text, whose unclosed value or tag may hold anything (no call is looked for in it)"""
        self.broken += self.cur["carried"]
        if self.cur["index"] is not None and self.cur["held"] is None:
            self.open.append(self.cur["start"])
        if not self.text.startswith(TOOL_OPEN, self.cur["start"]):
            self.loose.append(self.cur["start"])
        self.cur, self.state = None, "seek"
        return False


def unparsed_tool_call(text):
    """the tool-call markup after the last complete call that is not a call itself (ToolCallParser.unparsed)"""
    p = ToolCallParser([])
    p.feed(text, final=True)
    return p.unparsed()


def parse_tool_calls(text, tools):
    """the complete tool calls in text (ToolCallParser)"""
    p = ToolCallParser(tools)
    p.feed(text, final=True)
    return p.calls


def closing_calls(text, tools):
    """(the calls that end text, the thinking of a reply the model ended there, how many complete calls right before them
    are not returned, the parser that read them). The calls: the complete ones with only whitespace between and after
    them, each to one of tools. A call the text goes on from is a draft and never returned. Nor is one whose span holds
    another <tool_call>'s head: a value that quotes a call reads the same as a draft left open before the call"""
    if not tools or not text.rstrip().endswith("</tool_call>"):
        return [], 0, None
    p = ToolCallParser(tools)
    p.feed(text, final=True)
    if text[p.end:].strip():  # (no complete call: all of the text)
        return [], 0, None

    def counts(i):
        heads = CALL_HEAD_RE.finditer(text, p.spans[i][0] + 1, p.spans[i][1])
        return p.calls[i]["function"]["name"] in p.schemas and not any(m.group(1).strip() in p.schemas for m in heads)
    n = len(p.calls)
    row = n - 1  # where the calls with only whitespace between them begin
    while row and not text[p.spans[row - 1][1]:p.spans[row][0]].strip():
        row -= 1
    at = n
    while at > row and counts(at - 1):
        at -= 1
    return p.calls[at:], at - row if at < n else 0, p


def own_tags(call):
    """the parameters of a complete call whose text holds tags that may be the call's own, not the value's (OWN_TAGS_RE: a
    <function= right after a </parameter>, or after a </function> that no </parameter> comes before). A value read as
    JSON is left out: the tags are inside one of its strings"""
    args = call["function"]["arguments"]
    if VALUE_END not in args and "</function>" not in args:
        return []
    return [k for k, v in json.loads(args).items() if isinstance(v, str) and OWN_TAGS_RE.search(v)]


def _off(limit, above=False):
    """a check that a sampler field has its 'off' value: None, or <= limit (above: >= limit)"""
    def ok(v):
        if v is None:
            return True
        try:
            return float(v) >= limit if above else float(v) <= limit
        except (TypeError, ValueError, OverflowError):
            return False
    return ok


def finite(x):
    """the number x is finite as a float (an integer past a float's range is not)"""
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


# llama.cpp sampler fields the engine does not have (it samples with temperature, top_k, top_p, min_p and the presence /
# frequency penalties): accepted only with the value that turns them off (llama.cpp's web UI sends them all)
SAMPLER_OFF = {"mirostat": _off(0), "typical_p": _off(1, True), "typ_p": _off(1, True), "tfs_z": _off(1, True),
               "xtc_probability": _off(0), "dry_multiplier": _off(0), "top_n_sigma": _off(0), "dynatemp_range": _off(0),
               "min_tokens": _off(0), "n_probs": _off(0)}


# llama-server's --reasoning-format values: auto = deepseek (reasoning_content, streamed too: the default),
# deepseek-legacy (the content keeps the thinking block too; a stream only there), none (the thinking stays in the content)
REASONING_FORMATS = ("auto", "deepseek", "deepseek-legacy", "none")
# the chat_template_kwargs the server hands to the template
TEMPLATE_KWARGS = ("enable_thinking", "preserve_thinking", "reasoning_effort")
def soft_switch(messages):
    """Qwen3's soft switches as a client sends them (Qwen3.8's template ignores them, so the server applies them): the
    last user message's text, else the leading system / developer message's, ending in /no_think (or an empty
    <think></think> block, as after the last user text or as a trailing assistant message) -> False, in /think -> True,
    either as a word of its own (the text's start or whitespace before it); None: no switch. The prompt keeps the text
    as sent."""
    def text(m):
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):  # (parts: the last text one)
            c = next((p["text"] for p in reversed(c) if isinstance(p, dict) and isinstance(p.get("text"), str)), None)
        return c if isinstance(c, str) else ""

    def switch(s):  # (read from its end: a pattern would step through all of a long text)
        s = s.rstrip()
        if s.endswith("</think>"):
            return False if s[:-len("</think>")].rstrip().endswith("<think>") else None
        # (a word of its own: at the text's start or after whitespace; src/think, ./no_think or a URL's /think is none)
        for word, on in (("/no_think", False), ("/think", True)):
            if s.endswith(word) and (len(s) == len(word) or s[-len(word) - 1].isspace()):
                return on
        return None
    msgs = [m for m in messages if isinstance(m, dict)]
    if msgs and msgs[-1].get("role") == "assistant" and re.fullmatch(r"\s*<think>\s*</think>\s*", text(msgs[-1])):
        return False
    user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
    s = switch(text(user)) if user is not None else None
    if s is None and msgs and msgs[0].get("role") in ("system", "developer"):
        s = switch(text(msgs[0]))
    return s


# llama.cpp's default sampler chain (its `samplers` field: names, or a string of their letters); the engine applies
# penalties, top_k, top_p, min_p and temperature in this order
SAMPLER_CHAIN = ("penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature")
SAMPLER_NAMES = {**{a: n for n in SAMPLER_CHAIN + ("infill", "adaptive_p") for a in (n, n.replace("_", "-"), n.replace("_", ""))},
                 **dict(zip("edskypmxti", SAMPLER_CHAIN + ("infill",))), "nucleus": "top_p", "temp": "temperature",
                 "typ": "typ_p"}


def check_samplers(v, penalties):
    """a request's `samplers` is accepted when it asks for what the engine does: top_k, top_p, min_p and temperature in
    llama.cpp's order (the other samplers in their default places: their parameters are checked to be off), penalties
    too when a penalty is set; unknown names are dropped, as llama.cpp does"""
    if isinstance(v, str):
        names = [SAMPLER_NAMES.get(c) for c in v]
    elif isinstance(v, list) and all(isinstance(n, str) for n in v):
        names = [SAMPLER_NAMES.get(n.lower()) for n in v]
    else:
        raise BadRequest("samplers: an array of sampler names or a string of sampler letters")
    names = [n for n in names if n]
    order = [SAMPLER_CHAIN.index(n) if n in SAMPLER_CHAIN else -1 for n in names]
    need = {"top_k", "top_p", "min_p", "temperature"} | ({"penalties"} if penalties else set())
    if min(order, default=0) < 0 or order != sorted(set(order)) or not need <= set(names):
        raise BadRequest(f"samplers: {v!r} is not supported: the megakernel samples with "
                         f"{', '.join(n for n in SAMPLER_CHAIN if n in need)} in llama.cpp's order (its default chain)")


def check_params(body):
    """400 for the request fields the server cannot honour (they would change the output and need engine work, e.g.
    logprobs, n > 1, constrained sampling): never ignored silently. Harmless ones (user, metadata, store, cache_prompt,
    llama-server's n_keep / n_discard (no context shift), response_fields / return_tokens (its /completion only),
    n_cache_reuse, sse_ping_interval, verbose) are accepted; samplers only in the order the engine samples."""
    def bad(field, why):
        raise BadRequest(f"{field}: {why}")
    if not isinstance(body.get("messages"), list):
        bad("messages", "an array of messages is required")
    if body.get("stream") is not None and not isinstance(body["stream"], bool):  # ("false" would stream)
        bad("stream", "true or false")
    for k in ("n", "n_cmpl"):
        if body.get(k) not in (None, 1):
            bad(k, "one choice per request (the engine runs one sequence): send several requests instead")
    if body.get("id_slot") not in (None, -1, 0):
        bad("id_slot", "the server has one slot, 0 (-1: any)")
    if body.get("n_indent") not in (None, 0):
        bad("n_indent", "not supported (llama-server's infill option: it ends a reply on indentation)")
    t = body.get("t_max_predict_ms")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or not finite(t)):
        bad("t_max_predict_ms", "a number of milliseconds (<= 0: no limit)")
    if body.get("samplers") is not None:
        try:
            pen = any(float(body.get(k) or 0) for k in ("presence_penalty", "frequency_penalty"))
        except (TypeError, ValueError, OverflowError):
            pen = False  # (sampling() refuses it)
        check_samplers(body["samplers"], pen)
    if body.get("logprobs") or body.get("top_logprobs") not in (None, 0):
        bad("logprobs", "token log-probabilities are not available from the megakernel (they need engine support)")
    if body.get("logit_bias"):
        bad("logit_bias", "not supported by the megakernel's sampler")
    rf = body.get("response_format")
    if rf is not None and not (isinstance(rf, dict) and rf.get("type", "text") == "text"):
        bad("response_format", "only {\"type\": \"text\"}: JSON modes need constrained sampling (a grammar), which the "
                               "megakernel does not have")
    for k in ("json_schema", "grammar"):
        if body.get(k):
            bad(k, "constrained sampling (a grammar) is not supported by the megakernel")
    tc = body.get("tool_choice")
    if tc not in (None, "auto", "none"):
        bad("tool_choice", "\"auto\" or \"none\": forcing a tool call (required / a named function) needs constrained "
                           "sampling, which the megakernel does not have")
    if body.get("tools") is not None and not isinstance(body["tools"], list):
        bad("tools", "an array of tools")
    for t in body.get("tools") or []:  # (as ToolCallParser reads them: a function object, or the tool itself)
        fn = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            bad("tools", f"each tool must be an object with an object as its function, not {str(t)[:80]!r}")
        if not isinstance(fn.get("name"), str) or not fn["name"]:
            bad("tools", f"each tool's function needs a name (a non-empty string), not {str(fn.get('name'))[:80]!r}")
        if fn.get("parameters") is not None and not isinstance(fn["parameters"], dict):
            bad("tools", f"{fn['name'][:80]}: parameters must be an object (a JSON Schema), not "
                         f"{str(fn['parameters'])[:80]!r}")
    if body.get("functions") or body.get("function_call"):
        bad("functions", "the legacy function-calling fields are not supported: use tools")
    if body.get("ignore_eos"):
        bad("ignore_eos", "not supported by the megakernel")
    if body.get("modalities") is not None and not isinstance(body["modalities"], list):
        bad("modalities", "an array of strings")
    if body.get("audio") or "audio" in (body.get("modalities") or []):
        bad("audio", "audio output is not supported")
    if body.get("add_generation_prompt") is False or body.get("continue_final_message"):
        bad("add_generation_prompt", "continuing the final message is not supported")
    for k, ok in SAMPLER_OFF.items():
        if not ok(body.get(k)):
            bad(k, f"{body.get(k)!r} is not supported: the megakernel samples with temperature, top_k, top_p, min_p "
                   "and the presence / frequency penalties only")
    if body.get("reasoning_format") is not None and body["reasoning_format"] not in REASONING_FORMATS:
        bad("reasoning_format", f"one of {', '.join(REASONING_FORMATS)}")
    if body.get("chat_template_kwargs") is not None and not isinstance(body["chat_template_kwargs"], dict):
        bad("chat_template_kwargs", "an object")


def stop_strings(v, field="stop"):
    """the stop strings of a request: a string or a list of strings (empty ones dropped, as llama-server does)"""
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
        raise BadRequest(f"{field} must be a string or a list of strings")
    v = [s for s in v if s]
    if len(v) > MAX_STOP or any(len(s) > MAX_STOP_LEN for s in v):
        raise BadRequest(f"{field}: at most {MAX_STOP} strings of at most {MAX_STOP_LEN} characters")
    return v


class StopMatcher:
    """Cuts the generated text at the first occurrence of a stop string, as llama-server does: on the raw text (reasoning,
    content and tool-call markup alike), the stop string and everything after it dropped. Text that could still become
    the start of a stop string is held back until the next piece decides it (or the end releases it). Hidden text (a
    control token's) is matched as the rest is, and never goes out. after: only the text behind this mark's first
    occurrence is matched (/v1/messages: </think>, as Anthropic's API matches outside the thinking)."""

    def __init__(self, stops, after=None):
        self.stops = stops
        self.after = after if stops else None
        self.tail = ""  # (before the mark: the end of the text so far, which may hold its start)
        self.held = ""
        self.mask = None  # whether each character of held is hidden; None: none is
        self.word = None  # the stop string found

    def _partial(self, buf):
        """length of the longest suffix of buf that is a proper prefix of a stop string"""
        best = 0
        for s in self.stops:
            j = buf.find(s[0], max(0, len(buf) - len(s) + 1))  # (scanned from the longest candidate)
            while 0 <= j and len(buf) - j > best:
                if s.startswith(buf[j:]):
                    best = len(buf) - j
                    break
                j = buf.find(s[0], j + 1)
        return best

    def feed(self, text, final=False, hidden=False):
        """the text that can go out now; after a match (self.word set) nothing more. hidden: the text is matched but
        does not go out"""
        if not self.stops or self.word is not None:
            return text if self.word is None and not hidden else ""
        if self.after:
            if hidden:
                return ""
            seen = self.tail + text
            i = seen.find(self.after)
            if i < 0:
                self.tail = seen[-(len(self.after) - 1):]
                return text
            cut = i + len(self.after) - len(self.tail)
            self.after = None
            return text[:cut] + self.feed(text[cut:], final)
        buf = self.held + text
        # (a match cannot start in text released before: its start would have been held)
        at = -1
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (at < 0 or i < at):
                at, self.word = i, s
        if at >= 0:
            cut = at
        else:
            keep = 0 if final else self._partial(buf)
            cut = len(buf) - keep
        self.held = buf[cut:] if at < 0 else ""
        if not hidden and self.mask is None:
            return buf[:cut]
        mask = (self.mask or [False] * (len(buf) - len(text))) + [hidden] * len(text)
        self.mask = mask[cut:] if at < 0 and any(mask[cut:]) else None
        return "".join(c for c, h in zip(buf[:cut], mask) if not h)


class OutputParser:
    """Splits the generated text into reasoning (before </think>), content and tool calls (ToolCallParser). The calls start
    at the first <tool_call> whose <function=NAME> names one of tools, or any function when the call is complete (the
    client answers that there is no such tool); any other <tool_call> is text. calls: the tool calls' stream events too,
    as ("tool_call", delta) with delta in the shape of an OpenAI stream's delta.tool_calls[] entry; one:
    parallel_tool_calls false. inline (reasoning_format): "only" (none): the thinking block stays in the content as
    generated, with the <think> the prompt opened it with; "both" (deepseek-legacy): there and as reasoning. A call inside
    the thinking is reasoning text; only when the model ends the reply there, right after complete calls (closing_calls),
    are those returned too, after the text."""

    def __init__(self, thinking, tools, calls=False, one=False, inline=None):
        self.mode = "reasoning" if thinking else "content_start"
        self.inline, self.opened = inline if thinking else None, False
        self.tools = tools
        self.tc = ToolCallParser(tools, calls, one) if tools else None
        self.buf = ""
        self.blank = []  # (the pieces of) the whitespace after the content so far, held until text follows it
        self.head = None  # in mode "head", at a <tool_call>: how far its call's head was read (read_head)
        # in mode "head", at the head of a call to a function that is not one of tools: the parser that looks for its
        # closing tags, how much of buf it has
        self.trial = None
        self.tool_sep = ""  # the whitespace between the content and the first tool call
        self.content_seen = False
        self.thought = []  # (with tools) the pieces of the reasoning so far, for closing_calls
        self.late = 0  # how many calls a reply that ended inside its thinking ends with
        self.late_before = 0  # how many complete calls right before those are not returned

    @property
    def calls(self):
        """the complete tool calls (OpenAI's shape)"""
        return self.tc.calls if self.tc else []

    def extra(self, call):
        """the parameters of a complete call whose value more than one </parameter> followed (ToolCallParser.extra)"""
        return self.tc.extra.get(call["id"], [])

    @property
    def broken(self):
        """how many calls the reply would carry were started and never completed (ToolCallParser.broken)"""
        return self.tc.broken if self.tc else 0

    def feed(self, text, final=False, ended=False):
        """returns [(kind, text)] with kind in {reasoning, content}, and ("tool_call", delta) (calls). ended (with final):
        the model ended the reply itself (not a limit or a stop string)"""
        out = []
        # (grown in place through a local, as in ToolCallParser.feed)
        b, self.buf = self.buf, ""
        b += text
        self.buf = b
        while True:
            if self.mode == "reasoning":
                i = self.buf.find("</think>")
                if i >= 0:
                    self._think(out, self.buf[:i], True)
                    self.buf = self.buf[i + len("</think>"):]
                    self.mode = "content" if self.inline else "content_start"  # (inline: the text as generated)
                    continue
                keep = 0 if final else len("</think>") - 1
                if len(self.buf) > keep:
                    self._think(out, self.buf[:len(self.buf) - keep], False)
                    self.buf = self.buf[len(self.buf) - keep:]
                if final and ended:
                    self._close_thinking(out)
                break
            if self.mode == "content_start":
                self.buf = self.buf.lstrip()
                if not self.buf:
                    break
                self.mode = "content"
                continue
            if self.mode == "content":
                i = self.buf.find(TOOL_OPEN) if self.tools else -1
                keep = 0 if final or not self.tools else len(TOOL_OPEN) - 1
                seg = self.buf[:i if i >= 0 else max(0, len(self.buf) - keep)]
                self.buf = self.buf[len(seg):]
                # trailing whitespace waits for more text: it is dropped before a tool call or the end
                body = seg.rstrip()
                if body:
                    out.append(("content", "".join(self.blank) + body))
                    self.blank.clear()
                if len(body) < len(seg):
                    self.blank.append(seg[len(body):])
                if i < 0:
                    break
                self.mode, self.head = "head", (len(TOOL_OPEN), 0)
                continue
            if self.mode == "head":
                if self.trial is None:
                    name, more = read_head(self.buf, *self.head)
                    if name is None and more and not final:
                        self.head = more
                        break
                    # (a head the reply's end cuts: ToolCallParser returns it as it returns a call cut later)
                    call = name in self.tc.schemas if name is not None else bool(more)
                    if name is not None and not call:
                        self.trial = ToolCallParser(self.tools), 0
                        continue
                    text = len(TOOL_OPEN)  # (not a call: the tag is text)
                else:
                    call, text = self._held_call(final)
                    if call is None:
                        break
                    self.trial = None
                blank, self.blank = "".join(self.blank), []
                if call:
                    self.tool_sep, self.mode = blank, "tools"
                    continue
                self.mode, t, self.buf = "content", self.buf[:text], self.buf[text:]
                # (blanks before the next <tool_call> wait as those after any content; at the reply's end all of it goes out)
                body = t.rstrip() if self.buf else t
                out.append(("content", blank + body))
                if len(body) < len(t):
                    self.blank.append(t[len(body):])
                continue
            # tools: everything from the first tool call
            for ev in self.tc.feed(self.buf, final):
                if ev[0] == "start":
                    out.append(("tool_call", {"index": ev[1], "id": ev[2], "type": "function",
                                              "function": {"name": ev[3], "arguments": ""}}))
                else:
                    out.append(("tool_call", {"index": ev[1], "function": {"arguments": ev[2]}}))
            self.buf = ""
            break
        out = [(k, t) for k, t in out if t]
        self.content_seen = self.content_seen or any(k == "content" for k, _ in out)
        return out

    def _held_call(self, final):
        """the call at the start of buf, to a function that is not one of tools, once it is decided: (True, 0) when it is
        complete, (False, n) when it was left open and its n characters are text, up to a new <tool_call> or the
        reply's end; (None, 0) before that. No call is looked for in the text of one left open: its unclosed value may
        hold anything"""
        p, seen = self.trial
        p.feed(self.buf[seen:], final)
        self.trial = p, len(self.buf)
        if p.spans and p.spans[0][0] == 0:
            return True, 0
        if p.left is not None or final:
            return False, len(self.buf) if p.left is None else p.left
        return None, 0

    def _think(self, out, text, end):
        """reasoning text (end: up to its </think>)"""
        if self.tools:
            if end:  # (it went on after its thinking: nothing in there is a call)
                self.thought.clear()
            else:
                self.thought.append(text)
        if self.inline != "only":
            out.append(("reasoning", text))
        if self.inline:
            out.append(("content", ("" if self.opened else "<think>\n") + text + ("</think>" if end else "")))
            self.opened = True

    def _close_thinking(self, out):
        """the model ended the reply inside its thinking: the calls that end it (closing_calls); one: as after any other
        text, the stream has the first only"""
        calls, self.late_before, p = closing_calls("".join(self.thought), self.tools)
        if not calls:  # (always without tools: no tc)
            return
        self.late = len(calls)
        self.tc.calls += calls
        self.tc.extra.update(p.extra)
        if self.tc.events:
            for i, c in enumerate(calls[:1] if self.tc.one else calls):
                out.append(("tool_call", {"index": i, "id": c["id"], "type": "function",
                                          "function": {"name": c["function"]["name"], "arguments": ""}}))
                out.append(("tool_call", {"index": i, "function": {"arguments": c["function"]["arguments"]}}))

    def unparsed(self, streamed=False):
        """the tool-call markup that is not a complete call (ToolCallParser.unparsed), as the rest of the content: the
        client gets the text, as from llama-server, instead of a call it would execute half-written. streamed: without
        a call the stream started (its client has it as a call whose arguments never became valid JSON)"""
        rest = self.tc.unparsed(streamed) if self.tc else ""
        return (self.tool_sep if self.content_seen else "") + rest if rest else ""

    def stray(self):
        """the text between or after the tool calls that no reply carries (ToolCallParser.stray)"""
        return self.tc.stray() if self.tc else []
