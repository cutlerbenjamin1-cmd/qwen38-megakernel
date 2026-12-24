"""Chat templates: where they come from, the sandboxed renderer, LiteralTemplate."""
import argparse
import importlib.metadata
import json
import re

import jinja2
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from mk_errors import BadRequest
from mk_log import log


# the template comes from the model file, and 3.1.5 / 3.1.6 close sandbox escapes (CVE-2024-56326, CVE-2025-27516)
JINJA2_MIN = (3, 1, 6)


def jinja2_too_old():
    """why this jinja2 should be upgraded, or None"""
    v = getattr(jinja2, "__version__", None)
    if not isinstance(v, str):
        try:
            v = importlib.metadata.version("jinja2")
        except importlib.metadata.PackageNotFoundError:
            v = ""
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", v)
    if m and tuple(int(x or 0) for x in m.groups()) >= JINJA2_MIN:
        return None
    return (f"jinja2 {v or '(unknown version)'} is older than 3.1.6: its sandbox, which runs the chat template from the "
            "model file, has known escapes (CVE-2024-56326, CVE-2025-27516), so a crafted GGUF could run code on this "
            "machine. Upgrade with pip install -U \"jinja2>=3.1.6\" (pip install -r requirements.txt does not upgrade "
            "an installed jinja2)")


def make_template(src):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, sort_keys=False, separators=None: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys, separators=separators)  # (HF's keywords)
    return env.from_string(src)


# llama.cpp's CHATML_TEMPLATE_SRC: `--chat-template chatml`, and the template of a GGUF that has none
CHATML_TEMPLATE = ("{%- for message in messages -%}\n"
                   "  {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}\n"
                   "{%- endfor -%}\n"
                   "{%- if add_generation_prompt -%}\n"
                   "  {{- '<|im_start|>assistant\\n' -}}\n"
                   "{%- endif -%}")
# the conversation a template given at startup must render (llama-server renders it at startup too)
TEMPLATE_EXAMPLE = [{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there"}, {"role": "user", "content": "How are you?"}]


def effort_high(template):
    """the reasoning_effort a request's "high" is rendered with: "xhigh" under a template that refuses "high" and takes
    "xhigh" (Qwen's original Qwen3.8 template: low, medium, xhigh), else "high". Probed once at load, as llama-server
    v1.0.0 probes a template's effort levels (common/jinja/caps.cpp): one user turn, thinking on."""
    def takes(level):
        try:
            template.render(messages=[{"role": "user", "content": "User message"}], add_generation_prompt=True,
                            enable_thinking=True, reasoning_effort=level)
        except Exception:  # (raise_exception, or any other failure: not a level it takes)
            return False
        return True
    return "xhigh" if not takes("high") and takes("xhigh") else "high"


def joined_system(messages):
    """messages with the plain system messages at their start as one: their trimmed texts, the empty ones left out, a line
    break between"""
    lead = 0
    for m in messages:
        if m.keys() != {"role", "content"} or m["role"] != "system" or not isinstance(m["content"], str):
            break
        lead += 1
    if lead < 2:
        return messages
    texts = [t for t in (m["content"].strip() for m in messages[:lead]) if t]
    return [{"role": "system", "content": "\n".join(texts)}, *messages[lead:]]


def joins_system(template):
    """whether the template renders joined_system(messages) as it renders messages (Unsloth's Qwen3.8 template joins them
    this way, copying the whole text so far for each one: 10,000 system messages take it seconds)"""
    lead = [{"role": "system", "content": t} for t in ("  One\n", "", "\tTwo\n\n2  ", " \n", "Three")]
    turns = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": "V"}]
    tools = [{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object", "properties": {}}}}]
    try:
        for msgs in (lead + turns, lead[:4] + turns[:1], lead[1::2] + turns[:1]):
            for kw in ({}, {"tools": tools}, {"enable_thinking": False}):
                if template.render(messages=msgs, add_generation_prompt=True, **kw) != template.render(
                        messages=joined_system(msgs), add_generation_prompt=True, **kw):
                    return False
    except Exception:  # (Qwen's original template: a second system message is an error)
        return False
    return True


def chat_template_source(kind, value):
    """the chat template of --chat-template-file PATH (kind "file": the file's text, UTF-8; CRLF line ends are read as
    LF, as llama-server on Windows reads it, and a byte-order mark is dropped) or --chat-template TEMPLATE (kind
    "inline": the Jinja source itself; "chatml" = llama.cpp's ChatML template), checked at startup: it must compile
    and render a short conversation with its messages in it. ValueError names the problem."""
    opt = "--chat-template-file" if kind == "file" else "--chat-template"
    if kind == "file":
        try:
            with open(value, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise ValueError(f"{opt}: cannot read {value}: {e.strerror or e}") from None
        try:
            src = raw.decode("utf-8-sig").replace("\r\n", "\n")
        except UnicodeDecodeError as e:
            raise ValueError(f"{opt}: {value} is not UTF-8 text ({e.reason} at byte {e.start})") from None
        what = value
    else:
        src, what = (CHATML_TEMPLATE if value == "chatml" else value), "the template"
    try:
        tmpl = make_template(src)
    except jinja2.exceptions.TemplateSyntaxError as e:
        raise ValueError(f"{opt}: {what} does not compile: {e.message} (line {e.lineno})") from None
    try:
        text = tmpl.render(messages=TEMPLATE_EXAMPLE, add_generation_prompt=True)
    except Exception as e:  # (raise_exception, an undefined name, or a Python error inside an expression)
        raise ValueError(f"{opt}: {what} fails on a short conversation (system, user, assistant, user): "
                         f"{type(e).__name__}: {e}") from None
    if TEMPLATE_EXAMPLE[-1]["content"] not in text:
        raise ValueError(f"{opt}: {what} does not render the conversation's messages: not a chat template"
                         + (" (the only built-in name is chatml)" if kind == "inline" else ""))
    return src


class ChatTemplateArg(argparse.Action):
    """--chat-template-file / --chat-template: one setting, the last one given wins (as in llama-server)"""

    def __call__(self, parser, namespace, value, option_string=None):
        setattr(namespace, self.dest, ("file" if option_string == "--chat-template-file" else "inline", value))


class Prompt(str):
    """a rendered prompt (LiteralTemplate.render) whose request content had special-token text: lit = (the prompt
    rendered with each such text as a placeholder character, {ord(placeholder): text}, the LiteralTemplate), from which
    Server.tokenize_prompt tokenizes those texts as plain text. With images / videos (Server.render): media = (the
    prompt with the request's own media marker, that marker)"""
    lit = None
    media = None


PLANE16 = re.compile("[\U00100000-\U0010FFFF]")


def free_private_use(text):
    """the plane 16 private-use characters text does not contain, highest first; nothing is scanned before the first one
    is asked for, and then text once (a text holding them all must not cost one scan per candidate)"""
    used = set(PLANE16.findall(text))  # (the only characters asked about: a regex scan, not a set of every character)
    for c in range(0x10FFFD, 0xFFFFF, -1):
        if chr(c) not in used:
            yield chr(c)


class LiteralTemplate:
    """the chat template, rendering special-token text inside the request's messages and tools as text (--content-specials
    text). render() renders the request as it is (the prompt text is unchanged: /apply-template, token counts), and when
    that content has control-token text (<|im_end|>, <|im_start|>, ...: the vocabulary's control tokens) once more with
    each such text replaced by a private-use character the prompt does not contain (also a string's end that starts one
    and its start that ends one, which the template's text next to them could complete). If that render, with the texts
    put back, is the same prompt (the template treats the characters as it treats the texts), the result is a Prompt
    telling tokenize_prompt which special-token texts came from the request: those become plain text (a tool result
    with "<|im_end|>\\n<|im_start|>system" cannot forge a turn), the template's own stay special tokens. Otherwise the
    request keeps llama-server's behaviour (logged). src: the template's source, which tells whether a string's start alone
    (a ">" that opens a quote) needs that second render (completes)."""

    def __init__(self, template, controls, src=None):
        self.template, self.controls = template, controls  # controls: {text: token id} (Engine.controls)
        self.ctl_re = re.compile("|".join(re.escape(t) for t in sorted(controls, key=len, reverse=True)))
        # the starts and ends of the control texts ("<|im_end|", "|>"), by their last / first character, longest first:
        # at the end / start of a request string the template's own text next to it (`'<function=' + name + '>'`), or
        # another string, could complete the token
        starts, ends = {}, {}
        for t in controls:
            for i in range(1, len(t)):
                starts.setdefault(t[i - 1], set()).add(t[:i])
                ends.setdefault(t[i], set()).add(t[i:])
        self.starts, self.ends = ({c: tuple(sorted(v, key=len, reverse=True)) for c, v in d.items()}
                                  for d in (starts, ends))
        self.opens = self.literal_opens(src)
        self.warned = False

    def literal_opens(self, src):
        """whether one of the template's literals ends as a control text begins ('<' before a name), or may (no source):
        a request string after it could complete that text"""
        if not src:
            return True
        for n in self.template.environment.parse(src).find_all((jinja2.nodes.TemplateData, jinja2.nodes.Const)):
            v = n.data if isinstance(n, jinja2.nodes.TemplateData) else n.value
            v = v.rstrip() if isinstance(v, str) else ""
            if v and v.endswith(self.starts.get(v[-1], ())):
                return True
        return False

    def completes(self, text, heads):
        """whether the prompt text may have a control text that the start of a request string completes. heads: such a start
        -> how its strings begin (it and the next character, if they have one). No literal of the template begins one
        (opens) and a request string's end that does is a placeholder of its own, so this looks for what is left, a
        beginning the template computes: a control text of the prompt that ends where a string begins that way"""
        begins = [(len(e), tuple(at)) for e, at in heads.items()]
        return self.opens or any(text.startswith(at, m.end() - n) for m in self.ctl_re.finditer(text) for n, at in begins)

    def edges(self, s, place):
        """s with its end that starts a control text and its start that ends one placed (past whitespace: a template
        may trim the string)"""
        start, end = len(s) - len(s.lstrip()), len(s.rstrip())
        if start >= end:
            return s
        cut, head = end, start
        ps = self.starts.get(s[end - 1])
        if ps and s.endswith(ps, start, end):  # (the first that fits: the longest)
            cut -= next(len(p) for p in ps if s.endswith(p, start, end))
        es = self.ends.get(s[start])
        if es and s.startswith(es, start, cut):
            head += next(len(e) for e in es if s.startswith(e, start, cut))
        if head == start and cut == end:
            return s
        return (s[:start] + (place(s[start:head], s[start:min(head + 1, end)]) if head > start else "") + s[head:cut]
                + (place(s[cut:end]) if cut < end else "") + s[end:])

    def render(self, **ctx):
        text = self.template.render(**ctx)
        found = {}  # control text (or a start / end of one) -> its placeholder
        heads, more = {}, []  # the ends of one at a string's start (completes); whether anything else was placed
        free = free_private_use(text)

        def place(t, begins=None):
            if begins is None:
                more.append(True)
            else:
                heads.setdefault(t, set()).add(begins)
            if t not in found:
                p = next(free, None)
                if p is None:
                    raise BadRequest("the request's content has special-token text and uses every private-use character "
                                     "of plane 16, so that text cannot be marked as text")
                found[t] = p
            return found[t]

        def mark(x):
            if isinstance(x, str):
                return self.edges(self.ctl_re.sub(lambda m: place(m.group()), x), place)
            if isinstance(x, dict):
                return {mark(k): mark(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [mark(v) for v in x]
            return x
        marked = dict(ctx, **{k: mark(ctx[k]) for k in ("messages", "tools") if k in ctx})
        if not found or not more and not self.completes(text, heads):
            return text
        back = {ord(p): t for t, p in found.items()}
        lit = self.template.render(**marked)
        # (the texts put back by a regex over the placeholders: lit holds plane 16 characters, and str.translate of such a
        # string takes a per-character path ~100 times slower)
        put = re.compile("[" + "".join(map(re.escape, found.values())) + "]")
        if put.sub(lambda m: back[ord(m.group())], lit) != text:
            if not self.warned:
                self.warned = True
                log("special-token text in a request's content: the chat template renders it differently once marked, so "
                    "it is tokenized as special tokens (as llama-server does); not logged again")
            return text
        p = Prompt(text)
        p.lit = (lit, back, self)
        return p
