"""API completeness of server/mk_server.py without a GPU:
tool calls whose values hold tool-call markup, tool-call arguments streamed as they are generated (OpenAI and Anthropic
shapes, the official SDKs' stream accumulators when installed), Anthropic typed tools and unknown blocks, the context
overflow error, reasoning format and template defaults, llama-server's extra request fields, streams that open when the
prompt's processing starts and keep alive through it, chunked request bodies."""
import base64
import http.client
import io
import json
import os
import socket
import sys
import time
import types
import unittest
from unittest import mock

from test_mk_server import (ROOT, TEMPLATE, TOOLS, _FakeVisionLib, _HttpCase, _ScriptEngine, _load_mk_server, _request,
                            _sse, _sse_events)

WRITE = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}, "opts": {"type": "object"}}}}}]


def _call(name, **params):
    """Qwen's markup of a call (values as given: strings raw, others as their JSON text)"""
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _row(*calls):
    """Qwen's markup of several calls (each _call's) in one <tool_call>"""
    return "<tool_call>\n" + "\n".join(c[len("<tool_call>\n"):-len("\n</tool_call>")] for c in calls) + "\n</tool_call>"


def _pieces(text, n=3):
    return [text[i:i + n] for i in range(0, len(text), n)]


def _accumulate(deltas):
    """an OpenAI stream's tool_calls deltas by index, as the SDKs accumulate them: (calls, the deltas of each index)"""
    calls, per = {}, {}
    for tc in deltas:
        per.setdefault(tc["index"], []).append(tc)
        c = calls.setdefault(tc["index"], {"id": tc.get("id"), "type": tc.get("type"), "function": {"name": "", "arguments": ""}})
        for k in ("name", "arguments"):
            c["function"][k] += tc["function"].get(k) or ""
    return [calls[i] for i in sorted(calls)], per


class ToolCallParserTests(unittest.TestCase):
    """a value runs to the </parameter> its call goes on after; the incremental parser's decisions do not depend on the
    pieces"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def test_a_value_may_hold_tool_call_markup(self) -> None:
        mk = self.mk
        # (a value that holds a <tool_call> tag: the call is parsed, nothing is left as text)
        probe = "<tool_call>\n<function=f>\n<parameter=x>\n<tool_call>\n</parameter>\n</function>\n</tool_call>"
        calls = mk.parse_tool_calls(probe, [])
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], [("f", {"x": "<tool_call>"})])
        self.assertEqual(mk.unparsed_tool_call(probe), "")
        doc = "Calls look like <tool_call>\n<function=read>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>, see."
        text = _call("write", path="notes.md", content=doc) + "\n" + _call("write", path="b", content="2")
        calls = mk.parse_tool_calls(text, WRITE)
        self.assertEqual([json.loads(c["function"]["arguments"])["content"] for c in calls], [doc.split("\n</parameter>")[0], "2"])
        # an example call inside a value that never closes (cut by max_tokens) is not run
        cut = "<tool_call>\n<function=write>\n<parameter=content>\nlike <tool_call>\n<function=rm>\n</function>\n</tool_call>\n"
        self.assertEqual((mk.parse_tool_calls(cut, WRITE), mk.unparsed_tool_call(cut)), ([], cut))
        # a new <tool_call> between the parameters (not in a value): the first was left open, the second is a call
        text = "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n" + _call("b", y="2")
        self.assertEqual([c["function"]["name"] for c in mk.parse_tool_calls(text, [])], ["b"])

    def test_values_and_types(self) -> None:
        args = lambda text, tools=WRITE: [json.loads(c["function"]["arguments"]) for c in self.mk.parse_tool_calls(text, tools)]
        self.assertEqual(args(_call("write", path="123", mode=7, opts={"a": [1]})), [{"path": "123", "mode": 7, "opts": {"a": [1]}}])
        self.assertEqual(args(_call("write", mode="seven")), [{"mode": "seven"}])  # (not JSON: the text)
        self.assertEqual(args(_call("other", n="12", s="text", b="true", e="")), [{"n": 12, "s": "text", "b": True, "e": ""}])
        self.assertEqual(args("<tool_call>\n<function=write>\n<parameter=content>\n\na\n\n</parameter>\n</function>\n</tool_call>"),
                         [{"content": "\na\n"}])  # (one newline at each end belongs to the markup)
        self.assertEqual(args("<tool_call><function=write><parameter=path>p</parameter></function></tool_call>"), [{"path": "p"}])
        self.assertEqual(args("<tool_call>\n<function=free>\n</function>\n</tool_call>", []), [{}])

    def _events(self, text, tools, n):
        return self._fed(_pieces(text, n), tools)

    def _fed(self, pieces, tools):
        p = self.mk.ToolCallParser(tools, events=True)
        evs = []
        for piece in pieces:
            evs += p.feed(piece)
        evs += p.feed("", final=True)
        return p, evs

    def _every_split(self, text, tools=WRITE, twice=False):
        """the arguments of text's calls, None for a call the stream starts that never completes: the same non-streamed,
        in pieces of 1 to 8 characters and in two pieces cut anywhere, the streamed fragments as well (twice: a call has a
        parameter twice, so its fragments hold both values and only what a JSON parser reads is the same)"""
        whole = self.mk.ToolCallParser(tools)
        whole.feed(text, final=True)
        want = [c["function"] for c in whole.calls]
        first = None
        for pieces in [_pieces(text, n) for n in range(1, 9)] + [[text[:i], text[i:]] for i in range(len(text) + 1)]:
            p, evs = self._fed(pieces, tools)
            self.assertEqual(([c["function"] for c in p.calls], p.unparsed(), p.stray(), p.broken),
                             (want, whole.unparsed(), whole.stray(), whole.broken), (text, pieces))
            sent = [[ev[2], ""] for ev in evs if ev[0] == "start"]
            for ev in evs:
                if ev[0] == "args":
                    sent[ev[1]][1] += ev[2]
            done = {c["id"]: c["function"]["arguments"] for c in p.calls}
            for cid, frags in sent:
                if cid in done:
                    same = json.loads if twice else str
                    self.assertEqual(same(frags), same(done[cid]), (text, pieces))
                else:
                    with self.assertRaises(ValueError):
                        json.loads(frags)
            got = [(cid in done, frags) for cid, frags in sent]
            first = first or got
            self.assertEqual(got, first, (text, pieces))
        return [json.loads(frags) if ok else None for ok, frags in first or []]

    def test_a_value_may_hold_its_own_closing_tag(self) -> None:
        # (a file that holds the tag arrives whole: the tag ends the value only where the call goes on after it)
        code = "k = t.find(\"</parameter>\", at)\nif k < 0:\n    return None\n"
        for doc in (code, "\n</parameter>\n\ntext", "a\n</parameter>\n</parameter>\nb",
                    "<p>\n<parameter key=\"a\">1</parameter>\n<parameter key=\"b\">2</parameter>\n</p>",
                    "a </function> b </function>\n</tool_call> c", "</parameter>\n<function=write>", "</parameter>\n</tool_call> c",
                    # (one closing tag of the two)
                    "a\n</parameter>\n</function>\nb", "</parameter></function>", "a</parameter> </function>\n</function>\n</tool",
                    "a\n</parameter>\n</function>\n<tool_call> b", "a\n</parameter>\n</function>\n<parameter=path>\nb",
                    "</parameter>\n<tool_call> c", "</parameter>\n<tool_call>\n<function=other>\n",
                    # (what follows looks like a parameter's head and is none: no name, a line break in it)
                    "one</parameter><parameter=>", "one\n</parameter>\n<parameter=path\n>"):
            self.assertEqual(self._every_split(_call("write", path="p", content=doc, mode=3)), [{"path": "p", "content": doc, "mode": 3}])
            self.assertEqual(self._every_split(_call("write", content=doc) + "\n" + _call("write", path="q")),
                             [{"content": doc}, {"path": "q"}])
        # (a value of another type: its JSON holds the tag in a string)
        self.assertEqual(self._every_split(_call("write", opts={"a": "x</parameter>\ny", "b": [1]}, path="p")),
                         [{"opts": {"a": "x</parameter>\ny", "b": [1]}, "path": "p"}])

    def test_of_several_closing_tags_in_a_row_the_first_ends_the_value(self) -> None:
        for more in ("\n</parameter>", "</parameter>", "\n</parameter> \n</parameter></parameter>\n\n</parameter>"):
            for text, want in ((_call("write", content="ls" + more), {"content": "ls"}),
                               (_call("write", content="ls" + more, mode=3), {"content": "ls", "mode": 3}),
                               (_call("write", mode="3" + more, path="p"), {"mode": 3, "path": "p"}),
                               (_call("write", opts='{"a": 1}' + more), {"opts": {"a": 1}}), (_call("write", content=more), {"content": ""}),
                               (_call("write", content="a</parameter>b" + more), {"content": "a</parameter>b"})):
                self.assertEqual(self._every_split(text), [want], text)
                p = self.mk.ToolCallParser(WRITE)
                p.feed(text, final=True)
                self.assertEqual([len(k) for k in p.extra.values()], [1], text)
            # (other text behind the last one: all of them are the value's)
            doc = "ls" + more + "\nx"
            self.assertEqual(self._every_split(_call("write", content=doc)), [{"content": doc}])

    def test_several_functions_in_one_tool_call_are_several_calls(self) -> None:
        a, b, free = _call("write", path="p", content="x\ny"), _call("write", content="z", mode=3), _call("write")
        other, O = _call("other", n=1), {"n": 1}
        A, B = {"path": "p", "content": "x\ny"}, {"content": "z", "mode": 3}
        for text, want in ((_row(a, b), [A, B]), (_row(a, a, b), [A, A, B]), (_row(free, b), [{}, B]), (_row(a, free), [A, {}]),
                           (_row(free, free), [{}, {}]), (_row(a, b).replace("\n", ""), [{**A, "content": "xy"}, B]),
                           (_row(a, b).replace("</function>\n<f", "</function> \n\n <f"), [A, B]), (_row(a, b) + "\n" + a, [A, B, A]),
                           (_row(_call("write", content="ls\n</parameter>"), b), [{"content": "ls"}, B]),
                           # (the second left open by a new <tool_call>, or at the end)
                           (_row(a, b)[:-len("</function>\n</tool_call>")] + a, [A, None, A]),
                           (_row(a, b)[:-len("</tool_call>")], [A, None]), (_row(a, b)[:-1], [A, None]),
                           # (to a function that is not offered: a call as well, which the stream has once it is complete)
                           (_row(a, other), [A, O]), (_row(a, other, b), [A, O, B]), (_row(other, other), [O, O]),
                           (_row(free, other) + a, [{}, O, A]), (_row(a, other)[:-1], [A]),
                           (_row(a, other)[:-len("</function>\n</tool_call>")] + a, [A, A])):
            self.assertEqual(self._every_split(text), want, text)
        # a head that is none begins no call: the text stays in the value before it
        for head in ("<function=>", "<function=wri\nte>"):
            doc = "a\n</parameter>\n</function>\n" + head + "\n<parameter=path>\nb"
            self.assertEqual(self._every_split(_call("write", content=doc)), [{"content": doc}], head)
        # (nor does one right behind the </parameter>, without this call's </function>)
        doc = "a\n</parameter>\n<function=write>\n<parameter=path>\nb"
        self.assertEqual(self._every_split(_call("write", content=doc)), [{"content": doc}])

    def test_what_ends_a_value(self) -> None:
        # a parameter given twice: both are parameters, the last one wins
        text = _call("write", path="a", content="1").replace("</function>", "<parameter=path>\nb\n</parameter>\n</function>")
        self.assertEqual(self._every_split(text, twice=True), [{"path": "b", "content": "1"}])
        # text that is the call's own markup cannot be told from it: a parameter, the closing tags
        self.assertEqual(self._every_split(_call("write", path="p", content="a\n</parameter>\n<parameter=path>\nq"), twice=True),
                         [{"path": "q", "content": "a"}])
        self.assertEqual(self._every_split(_call("write", content="a\n</parameter>\n</function>\n</tool_call>\nb")), [{"content": "a"}])
        # a parameter the schema does not list is one of the call's own (the client can refuse it), not text of the value
        # before it, whatever the schema says about other names
        self.assertEqual(self._every_split(_call("write", content="one", colour="red", path="p")),
                         [{"content": "one", "colour": "red", "path": "p"}])
        self.assertEqual(self._every_split(_call("write", content="one</parameter><parameter=pat>")), [{"content": "one", "pat": ""}])
        text = _call("f", a="1", b="2")
        fn = lambda **params: [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", **params}}}]
        a = {"a": {"type": "string"}}
        for tools in ([], fn(), fn(properties={})):
            self.assertEqual(self._every_split(text, tools), [{"a": 1, "b": 2}], tools)
        for more in ({}, {"additionalProperties": False}, {"additionalProperties": {"type": "string"}}, {"additionalProperties": {}},
                     {"patternProperties": {"^b": {}}}, {"anyOf": [{"properties": {"b": {}}}]}):
            self.assertEqual(self._every_split(text, fn(properties=a, **more)), [{"a": "1", "b": 2}], more)
        # a call left open after a value: a new call's head ends it, with or without one closing tag before it
        for gap in ("", "</tool_call>\n", "</function>\n"):
            text = "<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>\n" + gap + _call("write", path="b")
            self.assertEqual(self._every_split(text), [None, {"path": "b"}])
        # a call without its </tool_call> is no call: its text, whatever follows
        text = _call("write", path="p")[:-len("</tool_call>")]
        for tail in ("", "done", "</function>"):
            self.assertEqual(self._every_split(text + tail), [None], tail)
            self.assertEqual(self.mk.unparsed_tool_call(text + tail), text + tail)
        # cut after a value's tag: the value ends there, the call is left open
        for tail in ("", "\n", "\n</func", "\n<parameter=con", "\n</function>", "\n</function>\n</tool"):
            p, evs = self._events("<tool_call>\n<function=write>\n<parameter=path>\na\n</parameter>" + tail, WRITE, 3)
            self.assertEqual((p.calls, "".join(ev[2] for ev in evs if ev[0] == "args"), p.broken), ([], '{"path": "a"', 1), tail)

    def test_pieces_do_not_matter_and_fragments_add_up(self) -> None:
        texts = [_call("write", path="a\\b \"q\" é", content="x\ny\n" * 5, mode=3) + "\n\n" + _call("free"),
                 "<tool_call>\n<function=write>\n<parameter=content>\n<tool_call></parameter>\n</function>\n</tool_call>",
                 _call("write", path="p") + "\n<tool_call>\n<function=write>\n<parameter=path>\ncut",
                 "<tool_call>\n<function=write>\n<parameter=opts>\n{\"k\": 1}\n</parameter>\n</function>\nx</function>\n</tool_call>"]
        for text in texts:
            whole = self.mk.ToolCallParser(WRITE)
            whole.feed(text, final=True)
            for n in range(1, 9):
                p, evs = self._events(text, WRITE, n)
                self.assertEqual([c["function"] for c in p.calls], [c["function"] for c in whole.calls], (text, n))
                self.assertEqual(p.unparsed(), whole.unparsed(), (text, n))
                frags = {}
                for ev in evs:
                    frags[ev[1]] = frags.get(ev[1], "") + (ev[2] if ev[0] == "args" else "")
                ids = [ev[2] for ev in evs if ev[0] == "start"]
                for i, cid in enumerate(ids):
                    done = [c for c in p.calls if c["id"] == cid]
                    if done:
                        self.assertEqual(frags[i], done[0]["function"]["arguments"], (text, n))
                    else:
                        with self.assertRaises(ValueError):  # (a call left open never has valid JSON)
                            json.loads(frags[i])

    def _out(self, pieces, tools=WRITE):
        """OutputParser over pieces, streamed: (the content with the unparsed markup, the parser)"""
        p = self.mk.OutputParser(False, tools, calls=True)
        evs = [ev for piece in pieces for ev in p.feed(piece)] + p.feed("", final=True)
        return "".join(t for k, t in evs if k == "content") + p.unparsed(streamed=True), p

    def test_a_quoted_tag_is_text(self) -> None:
        # (a tag without the head of a call, or with one that a new <tool_call> or the reply's end leaves open: prose about
        # the format stays whole)
        for quoted in ("`<tool_call>`", "<tool_call>", "<tool_call>\n<function>", "<tool_call>\n\n<func", "<tool_call>\n<function=>",
                       "<tool_call><tool_call>", "<tool_call>\n<function=wri\nte>", "<tool_call><function=<tool_call>",
                       "`<tool_call> <function=NAME>`", "<tool_call>\n<function=a> \n <tool_call>\n<function=b>\n</function>"):
            prose = f"Calls start with {quoted} in this format.\n\nNow I write."
            for text, n in ((prose, 0), (prose + "\n\n" + _call("write", path="p"), 1)):
                for pieces in [[text]] + [_pieces(text, k) for k in range(1, 9)] + [[text[:i], text[i:]] for i in range(len(text))]:
                    got, p = self._out(pieces)
                    self.assertEqual((got, len(p.calls), p.stray(), p.broken), (prose, n, [], 0), (text, pieces))
        # the text after a quoted tag goes out as it comes, not at the reply's end
        p = self.mk.OutputParser(False, WRITE, calls=True)
        sent = "".join(t for piece in _pieces("Use `<tool_call>` then " + "word " * 20) for _, t in p.feed(piece))
        self.assertGreater(len(sent), 100)
        # a reply that ends inside a head: all of its text, as for a call cut later
        for tail in ("<tool_call>", "<tool_call>\n", "<tool_call>\n<function=wri"):
            for pieces in (["Ok.\n\n" + tail], _pieces("Ok.\n\n" + tail, 1)):
                self.assertEqual(self._out(pieces)[0], "Ok.\n\n" + tail)

    def _every_way(self, text, tools=WRITE):
        """(content, calls as (name, arguments), dropped text, calls left open) of text through OutputParser: the same not
        streamed, in pieces of 1 to 8 characters and in two cut anywhere, streamed or not"""
        want = None
        for pieces in [[text]] + [_pieces(text, n) for n in range(1, 9)] + [[text[:i], text[i:]] for i in range(1, len(text))]:
            for stream in (False, True):
                p = self.mk.OutputParser(False, tools, calls=stream)
                evs = [ev for piece in pieces for ev in p.feed(piece)] + p.feed("", final=True)
                content = "".join(t for k, t in evs if k == "content") + p.unparsed(streamed=stream)
                calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in p.calls]
                got = content, calls, p.stray(), p.broken
                want = want or got
                self.assertEqual(got, want, (pieces, stream))
                if stream:
                    sent, _ = _accumulate([t for k, t in evs if k == "tool_call"])
                    self.assertEqual([c["function"] for c in sent], [c["function"] for c in p.calls], (pieces, evs))
        return want

    def test_a_complete_call_to_a_function_not_offered_is_a_call(self) -> None:
        # (the client answers that there is no such tool, and the model corrects itself; as text the reply would end there)
        other, args = _call("other", path="p", n=1), {"path": "p", "n": 1}
        for text, want in ((other, ("", [("other", args)], [], 0)),
                           ("I look.\n\n" + other, ("I look.", [("other", args)], [], 0)),
                           ("<tool_call><function=other></function></tool_call>", ("", [("other", {})], [], 0)),
                           (other + "\n" + _call("write", path="q") + "\n" + _call("more"), (
                               "", [("other", args), ("write", {"path": "q"}), ("more", {})], [], 0)),
                           (_call("write", path="q") + "\n" + other, ("", [("write", {"path": "q"}), ("other", args)], [], 0)),
                           (other + "\ndone", ("", [("other", args)], ["done"], 0)),
                           # (one left open before it, or a quoted tag, is text; its blanks go as those before any call)
                           ("A <tool_call>\n<function=x>\n" + other, ("A <tool_call>\n<function=x>", [("other", args)], [], 0)),
                           ("The `<tool_call>` tag. \n" + other, ("The `<tool_call>` tag.", [("other", args)], [], 0)),
                           ("A <tool_call><function=x> b\n" + _call("write", path="q"), (
                               "A <tool_call><function=x> b", [("write", {"path": "q"})], [], 0))):
            self.assertEqual(self._every_way(text), want, text)
        # it counts once both closing tags are there: cut anywhere before, all of it is text
        for lead in ("", "I look.\n\n"):
            for n in range(len("<tool_call>"), len(other)):
                self.assertEqual(self._every_way(lead + other[:n]), (lead + other[:n], [], [], 0), n)
        # an unclosed value may hold anything: no call is looked for in it
        text = "<tool_call>\n<function=other>\n<parameter=doc>\nlike <tool_call><function=write></function></tool_call>\n"
        self.assertEqual(self._every_way(text), (text, [], [], 0))
        # text of the reply goes out as it comes, the undecided call when it is decided
        p = self.mk.OutputParser(False, WRITE, calls=True)
        self.assertEqual("".join(t for piece in _pieces("I look.\n" + other[:-1]) for _, t in p.feed(piece)), "I look.")
        self.assertEqual([t["function"] for _, t in p.feed(">")][0], {"name": "other", "arguments": ""})

    def test_several_functions_in_one_tool_call_through_the_reply(self) -> None:
        a, b, other = _call("write", path="p"), _call("write", content="z"), _call("other", n=1)
        A, B, O = ("write", {"path": "p"}), ("write", {"content": "z"}), ("other", {"n": 1})
        for text, want in ((_row(a, b), ("", [A, B], [], 0)), ("I look.\n\n" + _row(a, b) + "\ndone", ("I look.", [A, B], ["done"], 0)),
                           (_row(other, a), ("", [O, A], [], 0)), (_row(a, b) + "\n" + other, ("", [A, B, O], [], 0)),
                           (_row(a, other), ("", [A, O], [], 0)), (_row(other, other) + a, ("", [O, O, A], [], 0)),
                           ("I look.\n" + _row(a, other, b), ("I look.", [A, O, B], [], 0)),
                           ("A `<tool_call>` tag. " + _row(a, b), ("A `<tool_call>` tag.", [A, B], [], 0))):
            self.assertEqual(self._every_way(text), want, text)

    def test_two_calls_in_one_tool_call_cut_anywhere(self) -> None:
        """a reply cut inside the second call has the first one, and the second's markup as text; a stream has started a
        second call to an offered function by then, one to another function is text there too. Any pieces agree at every
        length"""
        for name in ("write", "other"):
            text = "I look.\n\n" + _row(_call("write", path="p", content="x\ny"), _call(name, content="z"))
            second = text.rindex("<function=")
            head = second + len(f"<function={name}>")  # (with it the first call is complete)
            for n in range(len("I look.\n\n<tool_call>"), len(text) + 1):
                cut, calls = text[:n], 0 if n < head else 1 if n < len(text) else 2
                begun = (n >= text.index("<function=write>") + len("<function=write>")) and calls < 2  # (a call is left open)
                for stream in (False, True):
                    sends = stream and begun and not (calls and name == "other")  # (the stream started the open one)
                    for pieces in ([cut], _pieces(cut, 1), _pieces(cut, 5), [cut[:second], cut[second:]]):
                        p = self.mk.OutputParser(False, WRITE, calls=stream)
                        evs = [ev for piece in pieces for ev in p.feed(piece)] + p.feed("", final=True)
                        content = "".join(t for k, t in evs if k == "content") + p.unparsed(streamed=stream)
                        at = (name, n, stream, len(pieces))
                        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in p.calls],
                                         [("write", {"path": "p", "content": "x\ny"}), (name, {"content": "z"})][:calls], at)
                        rest = "" if calls == 2 or sends else cut[len("I look."):] if not calls else "\n\n" + cut[second:]
                        self.assertEqual(content, "I look." + rest, at)
                        self.assertEqual((p.stray(), p.broken), ([], int(begun)), at)
                        sent, _ = _accumulate([t for k, t in evs if k == "tool_call"])
                        self.assertEqual(len(sent), calls + sends if stream else 0, at)
                        self.assertEqual([c["function"] for c in sent][:calls], [c["function"] for c in p.calls][:len(sent)], at)

    def test_a_second_call_to_a_function_not_offered_is_held(self) -> None:
        """the stream has the first call whole at the second's head, and all of the second at its end"""
        text = _row(_call("write", path="p"), _call("other", n="v" * 30))
        p, head = self.mk.OutputParser(False, WRITE, calls=True), text.index("<function=other>") + len("<function=other>")
        first = [d["function"] for ch in text[:head] for _, d in p.feed(ch)]
        self.assertEqual("".join(f["arguments"] for f in first), '{"path": "p"}')
        self.assertEqual([ev for ch in text[head:-1] for ev in p.feed(ch)], [])
        rest = [d for _, d in p.feed(text[-1])]
        self.assertEqual((rest[0]["index"], rest[0]["function"]["name"]), (1, "other"))
        self.assertEqual("".join(d["function"]["arguments"] for d in rest), json.dumps({"n": "v" * 30}))

    def test_several_calls_in_one_tool_call_render_as_one_each(self) -> None:
        """the next turn's prompt has each in a <tool_call> of its own, and reads back as the same calls"""
        text = _row(_call("write", path="p", content="x\ny"), _call("write", content="ls\n</parameter>", mode=3))
        calls = self.mk.parse_tool_calls(text, WRITE)
        for name in ("unsloth", "original"):
            tmpl = self.mk.make_template((ROOT / "tests" / "templates" / f"qwen38_{name}.jinja").read_text(encoding="utf-8"))
            msgs = self.mk.normalize_messages([{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": calls},
                                               {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}])
            turn = tmpl.render(messages=msgs, tools=None, add_generation_prompt=True).split("<|im_start|>assistant\n")[1]
            again = self.mk.parse_tool_calls(turn, WRITE)
            self.assertEqual((turn.count("<tool_call>"), turn.count("</tool_call>")), (2, 2), turn)
            self.assertEqual([c["function"] for c in again], [c["function"] for c in calls], name)

    def test_a_tag_still_completing_is_read_once(self) -> None:
        # (degenerate output: a name or a blank run that does not end. Each piece reads only its new text, so such a
        # reply costs about what a string value of its length does, not time growing with the square of its length:
        # 32k characters in pieces of 4 took 0.2-0.7 s each when every piece read the tag again, against ~10 ms)
        n = 32000

        def took(text):
            best = None
            for _ in range(3):
                p = self.mk.OutputParser(False, WRITE, calls=True)
                t0 = time.perf_counter()
                for piece in _pieces(text, 4):
                    p.feed(piece)
                p.feed("", final=True)
                best = min(best or 1e9, time.perf_counter() - t0)
            return best
        value = took("<tool_call>\n<function=write>\n<parameter=content>\n" + "v" * n)  # (read once, as it comes)
        for text in ("<tool_call>\n<function=" + "x" * n, "<tool_call>" + "\n" * n,
                     "<tool_call>\n<function=write>\n</function>" + " " * n,
                     "<tool_call>\n<function=write>\n<parameter=" + "y" * n,
                     "<tool_call>\n<function=write>\n<parameter=content>\n</parameter>" + "\n" * n,
                     "<tool_call>\n<function=write>\n<parameter=content>\n</parameter><parameter=" + "y" * n,
                     "<tool_call>\n<function=write>\n<parameter=content>\n" + "</parameter>" * (n // 12),
                     "<tool_call>\n<function=write>\n<parameter=content>\n" + "</parameter>" * (n // 12) + "x",
                     "<tool_call>\n<function=write>\n<parameter=content>\n</parameter></function><function=" + "y" * n,
                     "<tool_call>\n<function=write>\n</function>" + " " * (n // 2) + "<function=" + "y" * (n // 2),
                     "<tool_call>" + "<function=write></function>" * (n // 27), "<tool_call>" + "<function=x></function>" * (n // 23),
                     "<tool_call><function=write></function><function=x><parameter=content>" + "v" * n,
                     "<tool_call><function=other><parameter=content>" + "v" * n, "<tool_call><function=o>" * (n // 23),
                     "x" + "<tool_call>" * (n // 11), "x" + "\n" * (8 * n)):  # (blanks after the content wait for more text)
            self.assertLess(took(text), (4 * value + 0.05) * max(1, len(text) // n), text[:40])

    def test_strings_stream_typed_values_come_whole(self) -> None:
        text = _call("write", content="z" * 60, mode=12345)
        _, evs = self._events(text, WRITE, 2)
        frags = [ev[2] for ev in evs if ev[0] == "args"]
        self.assertGreater(sum("z" in f for f in frags), 20)  # (the string as it is generated)
        self.assertIn(', "mode": 12345', frags)  # (the integer whole, at its end)
        self.assertEqual(frags[-1], "}")

    def test_schema_types(self) -> None:
        """the JSON types a parameter's schema allows, as llama.cpp's common_chat_schema reads them"""
        mk = self.mk
        S, N, B, I, F, A, O = mk.T_STRING, mk.T_NULL, mk.T_BOOL, mk.T_INT, mk.T_NUMBER, mk.T_ARRAY, mk.T_OBJECT
        root = {"$defs": {"Mode": {"enum": ["r", "w"]}, "Pt": {"type": "object"},
                          "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"type": "null"}]}}, "items": [{"type": "string"}]}
        deep = {"type": "string"}
        for _ in range(200):
            deep = {"anyOf": [deep]}
        cases = [({"type": "string"}, S), ({"type": ["string", "null"]}, S | N),
                 ({"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}, S | N),  # (Pydantic Optional[str])
                 ({"oneOf": [{"type": "integer"}, {"type": "string"}], "anyOf": [{"type": "null"}]}, I | S),
                 ({"enum": ["1", "2"]}, S), ({"enum": [1, "a", None, 1.5]}, I | S | N | F), ({"const": True}, B),
                 ({"type": "string", "enum": [None]}, N), ({"type": ["string", "null"], "const": 5}, I),
                 ({"$ref": "#/$defs/Mode"}, S), ({"$ref": "#/$defs/Pt"}, O), ({"$ref": "#/items/0"}, S),
                 ({"$ref": "#/$defs/Loop"}, N), ({"$ref": "#/$defs/None"}, mk.T_ANY), ({"$ref": "other.json#/x"}, mk.T_ANY),
                 # (list indexes int() refuses though str.isdigit() takes them, and one past its digit limit)
                 ({"$ref": "#/items/\u00b2"}, mk.T_ANY), ({"$ref": "#/items/" + "0" * 5000}, mk.T_ANY),
                 ({"allOf": [{"type": ["string", "integer"]}, {"type": ["integer", "null"]}]}, I),
                 ({"type": "string", "allOf": [{"enum": ["a", 1]}]}, S | I), ({"type": "number"}, F | I),
                 ({"type": "object", "allOf": [{"type": "array"}]}, A),
                 ({"properties": {}, "allOf": [{"type": "string"}]}, O), ({"additionalProperties": {}}, O),
                 ({"additionalProperties": True}, mk.T_ANY), ({"items": {}}, A), ({"pattern": "x"}, S),
                 ({"format": "date-time"}, S), ({"format": "email"}, mk.T_ANY), ({}, mk.T_ANY),
                 ({"description": "d"}, mk.T_ANY), ({"type": ""}, mk.T_ANY), ({"type": None}, mk.T_ANY),
                 # (what llama.cpp's builder refuses: any type here)
                 ({"type": "file"}, mk.T_ANY), ({"type": []}, mk.T_ANY), ({"type": 5}, mk.T_ANY), (True, mk.T_ANY),
                 ({"anyOf": []}, mk.T_ANY), ({"enum": []}, mk.T_ANY), ({"format": 5}, mk.T_ANY), (deep, mk.T_ANY)]
        for schema, want in cases:
            self.assertEqual(mk.schema_types(schema, root), want, schema)

    def test_values_are_typed_by_the_schema(self) -> None:
        """as llama.cpp's qwen3-coder parser: only string -> the text; no string -> JSON (the text when it is not
        JSON); string and others -> JSON only when the whole value is one of the others; no schema: any type"""
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {
            "os": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "sn": {"type": ["string", "null"]},
            "si": {"type": ["integer", "string"]}, "e": {"enum": ["1", "2"]}, "i": {"type": "integer"}, "any": {},
            "pt": {"$ref": "#/$defs/Pt"}}, "$defs": {"Pt": {"type": "object"}}}}}]
        cases = [("os", "1234", "1234"), ("os", "null", None), ("os", "true", "true"), ("os", "[1]", "[1]"),
                 ("sn", "42", "42"), ("sn", "null", None), ("sn", "nullish", "nullish"),
                 ("si", "42", 42), ("si", "1.5", 1.5), ("si", "-3e2", -300.0), ("si", "abc", "abc"), ("si", "true", "true"),
                 ("si", "[1]", "[1]"), ("si", " 42", " 42"), ("si", "42 ", "42 "), ("si", "42\n", "42\n"),
                 ("si", '"42"', '"42"'), ("si", "", ""), ("e", "1", "1"),
                 ("i", "7", 7), ("i", " 7", 7), ("i", "x", "x"), ("i", "NaN", "NaN"), ("i", "-Infinity", "-Infinity"),
                 ("i", "1e400", "1e400"), ("any", "-1E999", "-1E999"), ("any", "[1, 2e308]", "[1, 2e308]"), ("any", "1e300", 1e300),
                 ("any", "12", 12), ("any", "true", True), ("any", "null", None), ("any", '{"a": [1]}', {"a": [1]}),
                 ("any", "text", "text"), ("any", '"q"', '"q"'), ("any", " 12", " 12"), ("any", "-Infinity", "-Infinity"),
                 ("zz", "5", 5), ("zz", "five", "five"), ("pt", '{"x": 1}', {"x": 1})]
        for key, value, want in cases:
            text = _call("t", **{key: value})
            whole = self.mk.ToolCallParser(tools)
            whole.feed(text, final=True)
            got = json.loads(whole.calls[0]["function"]["arguments"], parse_constant=self.fail)  # (no NaN / Infinity)
            self.assertEqual(got, {key: want}, (key, value))
            self.assertIs(type(got[key]), type(want), (key, value))
            for n in (1, 2, 5):  # (a stream's pieces add up to the same arguments)
                p, evs = self._events(text, tools, n)
                self.assertEqual("".join(ev[2] for ev in evs if ev[0] == "args"), whole.calls[0]["function"]["arguments"])
        # a value that may still be one of the other types goes out at its end; one whose first character rules them
        # out, as it is generated
        for key, value, streamed in (("os", "hello world", True), ("os", "nullable " * 8, False), ("si", "1" * 40 + "x", False),
                                     ("any", "plain text", True)):
            _, evs = self._events(_call("t", **{key: value}), tools, 2)
            frags = [ev[2] for ev in evs if ev[0] == "args"]
            self.assertEqual(len(frags) > 4, streamed, (value, frags))


class ToolCallStreamTests(_HttpCase):
    """the stream's tool calls as they are generated, == the non-streamed reply's"""

    def _openai(self, pieces, body, served=None):
        """served: a (server, its HTTP side) of an earlier call to use again"""
        srv, http_ = served or self.serve(None)
        srv.eng = _ScriptEngine(pieces)
        base = {"messages": [{"role": "user", "content": "go"}], "tools": WRITE, "max_tokens": 500, **body}
        status, data = http_.post({**base, "stream": False})
        self.assertEqual(status, 200, data)
        whole = json.loads(data)["choices"][0]
        _, events = _sse(http_.raw(_request({**base, "stream": True}), until=b"0\r\n\r\n"))
        self.assertEqual(events[-1], b"[DONE]")
        deltas = [c for e in events[:-1] for c in json.loads(e)["choices"]]
        tcs = [tc for d in deltas for tc in d["delta"].get("tool_calls") or []]
        content = "".join(d["delta"].get("content") or "" for d in deltas)
        return whole, deltas, tcs, content, [d["finish_reason"] for d in deltas if d["finish_reason"]][-1]

    def test_openai_stream_shape_and_identity(self) -> None:
        text = "Writing.\n\n" + _call("write", path="/tmp/a.txt", content="line \"1\"\nline 2\né中", mode=420) + "\n" + \
            _call("write", path="/tmp/b", opts={"x": [1, 2]})
        whole, deltas, tcs, content, finish = self._openai(_pieces(text), {})
        calls, per = _accumulate(tcs)
        self.assertEqual((finish, whole["finish_reason"], content, whole["message"]["content"]),
                         ("tool_calls", "tool_calls", "Writing.", "Writing."))
        self.assertEqual(len(calls), 2)
        for i, (c, w) in enumerate(zip(calls, whole["message"]["tool_calls"])):
            first = per[i][0]
            self.assertEqual(set(first), {"index", "id", "type", "function"})
            self.assertEqual((first["type"], first["function"]), ("function", {"name": "write", "arguments": ""}))
            self.assertTrue(all(set(d) == {"index", "function"} and set(d["function"]) == {"arguments"} for d in per[i][1:]))
            self.assertGreater(len(per[i]), 4)  # (pieces, not one delta at the end)
            self.assertEqual(c["function"], w["function"])  # (byte for byte, the ids aside)
            self.assertTrue(c["id"].startswith("call_"))

    def test_parallel_tool_calls_false_and_stop_strings(self) -> None:
        text = _call("write", path="a") + "\n" + _call("write", path="b")
        lines = []
        with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
            whole, _, tcs, _, finish = self._openai(_pieces(text), {"parallel_tool_calls": False})
        # (the dropped call is on the console, streamed and not)
        self.assertEqual(sum("dropped 1 complete tool call after the first" in ln for ln in lines), 2, lines)
        calls, _ = _accumulate(tcs)
        self.assertEqual(([c["function"] for c in calls], finish), ([whole["message"]["tool_calls"][0]["function"]], "tool_calls"))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "a"})
        # a stop string inside a call: the call is left open (finish stop; streamed: arguments never valid JSON)
        whole, _, tcs, content, finish = self._openai(_pieces(_call("write", path="abcSTOPdef")), {"stop": ["STOP"]})
        self.assertEqual((whole["finish_reason"], whole["message"].get("tool_calls")), ("stop", None))
        self.assertTrue(whole["message"]["content"].startswith("<tool_call>"))
        calls, _ = _accumulate(tcs)
        self.assertEqual((finish, content, len(calls)), ("stop", "", 1))
        self.assertEqual(calls[0]["function"]["arguments"], '{"path": "abc')

    def test_markup_inside_a_value_streams_too(self) -> None:
        doc = "a <tool_call> b </function> c\n</parameter>\nd <parameter=x> </parameter> e"
        whole, _, tcs, content, finish = self._openai(_pieces(_call("write", content=doc)), {})
        calls, _ = _accumulate(tcs)
        self.assertEqual((finish, content), ("tool_calls", ""))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"content": doc})
        self.assertEqual(calls[0]["function"], whole["message"]["tool_calls"][0]["function"])

    def _three_apis(self, http_, tools=WRITE):
        """the calls, as (name, arguments' JSON text), of the same reply on each API, not streamed and streamed"""
        fn = tools[0]["function"]
        chat = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 900}
        out = []
        for path, body in (("/v1/chat/completions", {**chat, "tools": tools}),
                           ("/v1/messages", {**chat, "tools": [{"name": fn["name"], "input_schema": fn["parameters"]}]}),
                           ("/v1/responses", {"input": "go", "tools": [{"type": "function", **fn}]})):
            status, data = _post(http_.port, path, body)
            self.assertEqual(status, 200, data)
            o = json.loads(data)
            ev = [json.loads(ln[6:]) for ln in _post(http_.port, path, {**body, "stream": True})[1].decode().split("\n")
                  if ln.startswith("data: {")]
            if path == "/v1/chat/completions":
                sent, _ = _accumulate([t for e in ev for c in e["choices"] for t in c["delta"].get("tool_calls") or []])
                out += [[(c["function"]["name"], c["function"]["arguments"]) for c in calls]
                        for calls in (o["choices"][0]["message"].get("tool_calls") or [], sent)]
            elif path == "/v1/messages":
                out.append([(b["name"], json.dumps(b["input"], ensure_ascii=False)) for b in o["content"] if b["type"] == "tool_use"])
                sent = {e["index"]: [e["content_block"]["name"], ""] for e in ev if e["type"] == "content_block_start"
                        and e["content_block"]["type"] == "tool_use"}
                for e in ev:
                    if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                        sent[e["index"]][1] += e["delta"]["partial_json"]
                out.append([tuple(c) for c in sent.values()])
            else:
                pieces = {}
                for e in ev:
                    if e["type"] == "response.function_call_arguments.delta":
                        pieces[e["item_id"]] = pieces.get(e["item_id"], "") + e["delta"]
                last = [i for i in ev[-1]["response"]["output"] if i["type"] == "function_call"]
                self.assertEqual([pieces[i["id"]] for i in last], [i["arguments"] for i in last])
                out += [[(i["name"], i["arguments"]) for i in items if i["type"] == "function_call"] for items in (o["output"], last)]
        return out

    def test_a_parameter_the_schema_does_not_list_is_an_argument_of_its_own(self) -> None:
        """on each API, streamed or not, however the reply's text is cut into two pieces"""
        srv, http_ = self.serve(_ScriptEngine([]))
        text, want = _call("write", path="p", why="w"), [("write", '{"path": "p", "why": "w"}')]
        for i in range(1, len(text)):
            srv.eng = _ScriptEngine([text[:i], text[i:]])
            self.assertEqual(self._three_apis(http_), [want] * 6, i)

    def test_several_functions_in_one_tool_call_on_each_api(self) -> None:
        """streamed or not, however the reply's text is cut into two pieces, the second one offered or not;
        parallel_tool_calls false: the first"""
        srv, http_ = self.serve(_ScriptEngine([]))
        for name in ("write", "other"):
            text = _row(_call("write", path="p"), _call(name, mode=3))
            want = [("write", '{"path": "p"}'), (name, '{"mode": 3}')]
            for i in range(1, len(text)):
                srv.eng = _ScriptEngine([text[:i], text[i:]])
                self.assertEqual(self._three_apis(http_), [want] * 6, (name, i))
            lines = []
            with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
                for n in (1, 7, len(text)):
                    whole, _, tcs, content, finish = self._openai(_pieces(text, n), {"parallel_tool_calls": False}, (srv, http_))
                    sent = [(c["function"]["name"], c["function"]["arguments"]) for c in _accumulate(tcs)[0]]
                    self.assertEqual((sent, content, finish, whole["finish_reason"]), (want[:1], "", "tool_calls", "tool_calls"))
                    self.assertEqual([c["function"]["arguments"] for c in whole["message"]["tool_calls"]], ['{"path": "p"}'])
            self.assertEqual(sum("dropped 1 complete tool call after the first" in ln for ln in lines), 6, lines)

    def test_a_reply_cut_between_two_calls_of_one_tool_call(self) -> None:
        """by max_tokens at every length: streamed == not streamed, "length" unless both are complete"""
        served = self.serve(None)
        for name in ("write", "other"):
            text = _row(_call("write", path="p"), _call(name, mode=3))
            second = text.rindex("<function=")
            head = second + len(f"<function={name}>")
            for n in range(1, len(text) + 1):
                whole, _, tcs, content, finish = self._openai(list(text), {"max_tokens": n}, served)
                done = whole["message"].get("tool_calls") or []
                self.assertEqual(len(done), (n >= head) + (n == len(text)), (name, n))
                self.assertEqual((finish, whole["finish_reason"]), ("tool_calls" if n == len(text) else "length",) * 2, (name, n))
                sent = [c["function"] for c in _accumulate(tcs)[0]]
                self.assertEqual(sent[:len(done)], [c["function"] for c in done], (name, n))
                rest = "" if n == len(text) else text[second:n] if done else text[:n]
                self.assertEqual((whole["message"]["content"] or "", content), (rest, "" if len(sent) > len(done) else rest), (name, n))

    def test_tool_call_tags_around_an_argument_are_logged(self) -> None:
        """tags that are left in an argument, and a doubled </parameter> that was dropped behind one: the console names the
        argument, without its text"""
        inside, doubled = "tool-call tags inside 1 returned argument (write.content)", \
            "dropped a doubled </parameter> after 1 returned argument (write.content)"
        for doc, content, line in (("SECRET\n</parameter>\n</function>\n<function=>\n<parameter=content>\nb", None, inside),
                                   ("SECRET\n</parameter>\n<function=write>\n<parameter=content>\nb", None, inside),
                                   ("SECRET</parameter><parameter=>", None, inside), ("SECRET\n</parameter>", "SECRET", doubled),
                                   ("SECRET</parameter> </parameter></parameter>", "SECRET", doubled),
                                   # (quoted with other text behind it: nothing to say)
                                   ("SECRET </parameter> b", None, None), ("SECRET", None, None)):
            lines, (_, http_) = [], self.serve(_ScriptEngine(_pieces(_call("write", content=doc))))
            with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
                got = self._three_apis(http_)
            self.assertEqual(got, [got[0]] * 6, doc)
            self.assertEqual(json.loads(got[0][0][1]), {"content": doc if content is None else content})
            self.assertEqual((sum(line in ln for ln in lines) if line else 0, len(lines)), (6, 6) if line else (0, 0), (doc, lines))
            self.assertNotIn("SECRET", "".join(lines))
        # (in a value read as JSON they are inside its strings; two calls in one <tool_call> are parsed)
        for text in (_call("write", opts={"a": "SECRET</parameter><function=b>"}), _row(_call("write", path="p"), _call("write", mode=3))):
            lines, (_, http_) = [], self.serve(_ScriptEngine(_pieces(text)))
            with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
                self._three_apis(http_)
            self.assertEqual(lines, [], text)

    def test_a_call_to_a_function_not_offered_reaches_the_client(self) -> None:
        """on each API, streamed or not: a tool call by its name, finish as for any other; cut or left open, its text"""
        call, params = _call("other", path="p"), WRITE[0]["function"]["parameters"]
        user = [{"role": "user", "content": "go"}]
        for text, n, finish in (("I look.\n\n" + call, 900, "tool_calls"), ("I look.\n\n" + call[:-3], 900, "stop"),
                                ("I look.\n\n" + call, 20, "length")):
            pieces = _pieces(text)
            shown = "I look." if finish == "tool_calls" else "".join(pieces[:n])
            whole, _, tcs, content, end = self._openai(pieces, {"max_tokens": n})
            sent = [c["function"] for c in _accumulate(tcs)[0]]
            self.assertEqual((end, whole["finish_reason"], content, whole["message"]["content"]), (finish, finish, shown, shown))
            self.assertEqual(sent, [c["function"] for c in whole["message"].get("tool_calls") or []])
            self.assertEqual(sent, [{"name": "other", "arguments": '{"path": "p"}'}] if finish == "tool_calls" else [])
            _, http_ = self.serve(_ScriptEngine(pieces))
            anth = {"max_tokens": n, "messages": user, "tools": [{"name": "write", "input_schema": params}]}
            resp = {"max_output_tokens": n, "input": "go", "tools": [{"type": "function", "name": "write", "parameters": params}]}
            o = json.loads(_post(http_.port, "/v1/messages", anth)[1])
            self.assertEqual([(b["type"], b.get("text"), b.get("name"), b.get("input")) for b in o["content"]],
                             [("text", shown, None, None)] + [("tool_use", None, "other", {"path": "p"})] * len(sent))
            self.assertEqual(o["stop_reason"], {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"}[finish])
            ev = [json.loads(ln[6:]) for ln in _post(http_.port, "/v1/messages", {**anth, "stream": True})[1].decode().split("\n")
                  if ln.startswith("data: ")]
            self.assertEqual([(e["content_block"]["type"], e["content_block"].get("name")) for e in ev
                              if e["type"] == "content_block_start"], [("text", None)] + [("tool_use", "other")] * len(sent))
            self.assertEqual("".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta"), shown)
            last = [json.loads(ln[6:]) for ln in _post(http_.port, "/v1/responses", {**resp, "stream": True})[1].decode().split("\n")
                    if ln.startswith("data: ")][-1]["response"]
            for o in (json.loads(_post(http_.port, "/v1/responses", resp)[1]), last):
                self.assertEqual([(i["type"], i.get("name"), i.get("arguments")) for i in o["output"]],
                                 [("message", None, None)] + [("function_call", "other", '{"path": "p"}')] * len(sent))
                self.assertEqual(o["output"][0]["content"][0]["text"], shown)

    def test_text_after_a_call_is_dropped_and_logged(self) -> None:
        # (Qwen's template tells the model not to write after a call; when it does, the reply carries the calls only)
        text = ("Before.\n\n" + _call("write", path="a") + "\nbetween\n" + _call("write", path="b") + "\n\nAfter the call.\n")
        for n in (1, 3, 8):
            p = self.mk.OutputParser(False, WRITE)
            for piece in _pieces(text, n):
                p.feed(piece)
            p.feed("", final=True)
            self.assertEqual((len(p.calls), p.stray(), p.unparsed()), (2, ["between", "After the call."], ""), n)
        cut = self.mk.OutputParser(False, WRITE)  # (markup after the calls is the reply's text, not dropped)
        cut.feed(_call("write", path="a") + "\n<tool_call>\n<function=write>\n<parameter=path>\nx", final=True)
        self.assertEqual((cut.stray(), cut.unparsed()[:11]), ([], "<tool_call>"))
        self.assertEqual(self.mk.OutputParser(False, []).stray(), [])
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
            whole, _, tcs, content, finish = self._openai(_pieces(text), {})
        self.assertEqual((whole["message"]["content"], content, finish, len(tcs) > 2), ("Before.", "Before.", "tool_calls", True))
        self.assertEqual(err.getvalue().count("dropped 22 chars of text the model wrote between or after its tool calls"), 2)

    def test_anthropic_stream(self) -> None:
        text = "Let me write.\n\n" + _call("write", path="/x", content="q" * 40, mode=1) + "\n" + _call("write", path="/y")
        tools = [{"name": "write", "input_schema": WRITE[0]["function"]["parameters"]}]
        body = {"model": "m", "max_tokens": 500, "messages": [{"role": "user", "content": "go"}], "tools": tools}
        _, http_ = self.serve(_ScriptEngine(_pieces(text)))
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
        c.request("POST", "/v1/messages", json.dumps(body))
        whole = json.loads(c.getresponse().read())
        c.close()
        raw = http_.raw(_request({**body, "stream": True}).replace(b"/v1/chat/completions", b"/v1/messages"), until=b"0\r\n\r\n")
        _, ev = _sse_events(raw)
        starts = [(d["index"], d["content_block"]) for n, d in ev if n == "content_block_start"]
        self.assertEqual([b["type"] for _, b in starts], ["text", "tool_use", "tool_use"])
        inputs = {}
        for n, d in ev:
            if n == "content_block_delta" and d["delta"]["type"] == "input_json_delta":
                inputs.setdefault(d["index"], []).append(d["delta"]["partial_json"])
        self.assertGreater(len(inputs[1]), 4)
        uses = [b for b in whole["content"] if b["type"] == "tool_use"]
        for (i, b), u in zip(starts[1:], uses):
            self.assertEqual((b["name"], b["input"], b["id"][:6]), ("write", {}, "toolu_"))
            self.assertEqual(json.loads("".join(inputs[i])), u["input"])
        self.assertEqual(ev[-2][1]["delta"]["stop_reason"], "tool_use")
        self.assertEqual([n for n, _ in ev].count("content_block_stop"), 3)


class AnthropicBlockTests(_HttpCase):
    """Anthropic typed tools become functions, unknown content blocks are skipped (as llama-server), documents with
    a text source become text; each kind is a one-time console warning"""

    def test_typed_tools(self) -> None:
        notes = []
        tools = [{"name": "read", "description": "reads", "input_schema": {"type": "object", "properties": {}}},
                 {"type": "custom", "name": "c", "input_schema": {"type": "object"}},
                 {"type": "bash_20250124", "name": "bash"}, {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
                 {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]
        out = self.mk.anthropic_to_chat({"messages": [], "tools": tools}, notes)
        self.assertEqual([t["function"] for t in out["tools"]], [
            {"name": "read", "description": "reads", "parameters": {"type": "object", "properties": {}}},
            {"name": "c", "description": "", "parameters": {"type": "object"}},
            {"name": "bash", "description": "", "parameters": {}},
            {"name": "str_replace_based_edit_tool", "description": "", "parameters": {}},
            {"name": "web_search", "description": "", "parameters": {}}])
        self.assertEqual([k for k, _ in notes], ["anthropic-tool-bash_20250124", "anthropic-tool-text_editor_20250728",
                                                 "anthropic-tool-web_search_20250305"])
        for bad in ([{"type": "bash_20250124"}], ["bash"], [{"name": ""}]):
            with self.assertRaises(self.mk.BadRequest):
                self.mk.anthropic_to_chat({"messages": [], "tools": bad})

    def test_blocks(self) -> None:
        notes = []
        content = [{"type": "text", "text": "Summarize."},
                   {"type": "document", "title": "notes.txt", "source": {"type": "text", "media_type": "text/plain", "data": "A B"}},
                   {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "one"},
                                                                              {"type": "text", "text": "two"}]},
                    "context": "ctx"},
                   {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}},
                   {"type": "search_result", "source": "https://x", "title": "t", "content": [{"type": "text", "text": "s"}]},
                   {"type": "container_upload", "file_id": "f"}]
        msgs = [{"role": "user", "content": content},
                {"role": "assistant", "content": [
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
                    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
                    {"type": "text", "text": "Found it."},
                    {"type": "tool_use", "id": "toolu_9", "name": "read", "input": {"p": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_9", "content": [
                    {"type": "text", "text": "r1"}, {"type": "document", "source": {"type": "text", "data": "d1"}},
                    {"type": "search_result", "source": "u", "title": "t", "content": []}]}]}]
        m = self.mk.anthropic_to_chat({"messages": msgs}, notes)["messages"]
        self.assertEqual(m[0], {"role": "user", "content": [{"type": "text", "text": "Summarize."},
                                                             {"type": "text", "text": "notes.txt\n\nA B"},
                                                             {"type": "text", "text": "ctx\n\none\ntwo"},
                                                             {"type": "text", "text": "t\n\nhttps://x\n\ns"}]})
        self.assertEqual((m[1]["content"], [c["function"]["name"] for c in m[1]["tool_calls"]]), ("Found it.", ["read"]))
        self.assertEqual(m[2], {"role": "tool", "tool_call_id": "toolu_9", "content": "r1\nd1\nt\n\nu"})
        self.assertEqual(sorted({k for k, _ in notes}), [
            "anthropic-block-container_upload", "anthropic-block-server_tool_use",
            "anthropic-block-web_search_tool_result", "anthropic-doc-base64"])

    def test_a_tool_search_result_names_its_tools(self) -> None:
        refs = [{"type": "tool_reference", "tool_name": n} for n in ("a", "b")]
        body = {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": refs}]}]}
        notes = []
        self.assertEqual(self.mk.anthropic_to_chat(body, notes)["messages"],
                         [{"role": "tool", "tool_call_id": "t", "content": "Tool available: a\nTool available: b"}])
        self.assertEqual(notes, [])

    def test_thinking_blocks_join_and_a_tool_error_is_a_note(self) -> None:
        notes = []
        msgs = [{"role": "user", "content": "Q"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "a "}, {"type": "thinking", "thinking": "b"},
                                                  {"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "no such file",
                                              "is_error": True}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}]}]
        m = self.mk.anthropic_to_chat({"messages": msgs}, notes)["messages"]
        self.assertEqual(m[1]["reasoning_content"], "a b")
        self.assertEqual(m[2:], [{"role": "tool", "tool_call_id": "t1", "content": "no such file"}])  # (empty thinking: none)
        self.assertIn("anthropic-tool-error", {k for k, _ in notes})

    def test_a_prefill_and_fields_the_server_ignores_are_warnings(self) -> None:
        # (accepted: Claude Code sends some of these fields; never silent)
        body = {"max_tokens": 5, "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "{"}],
                "output_format": {"type": "json_schema", "schema": {"type": "object"}},
                "output_config": {"effort": "high", "format": {"type": "json_schema"}},
                "context_management": {"edits": [{"type": "clear_thinking_20251015"}]}, "container": "c1",
                "metadata": {"user_id": "u"}, "service_tier": "auto"}
        want = {"anthropic-prefill", "anthropic-field-output_format", "anthropic-field-output_config",
                "anthropic-field-context_management", "anthropic-field-container"}
        notes = []
        self.mk.anthropic_to_chat(body, notes)
        self.assertEqual({k for k, _ in notes}, want)
        notes = []
        self.mk.anthropic_to_chat({"messages": body["messages"][:1], "metadata": {"user_id": "u"}}, notes)
        self.assertEqual(notes, [])
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            status, data = _post(http_.port, path, body)
            self.assertEqual(status, 200, data)
        self.assertTrue(want <= srv.warned)

    def test_a_refused_request_is_a_400_while_another_request_has_the_engine(self) -> None:
        # (the request is converted before the engine's lock)
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        with srv.lock:
            status, data = _post(http_.port, "/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": 5}]})
        self.assertEqual(status, 400, data)
        self.assertEqual(json.loads(data)["type"], "error")
        self.assertEqual((srv.counters()["requests_bad"], srv.counters()["requests_failed"]), (1, 0))

    def test_output_config_effort_is_the_templates_reasoning_effort(self) -> None:
        # (Claude Code's /effort; it sends high by default: the template's default xhigh, so the same prompt as without it)
        base = {"max_tokens": 5, "messages": [{"role": "user", "content": "Q"}], "thinking": {"type": "adaptive"}}
        for eff, want in (("low", "low"), ("medium", "medium"), ("high", "xhigh"), ("xhigh", "xhigh"), ("max", "xhigh")):
            notes = []
            self.assertEqual(self.mk.anthropic_to_chat({**base, "output_config": {"effort": eff}}, notes)["reasoning_effort"],
                             want)
            self.assertEqual(notes, [])
        off = {**base, "output_config": {"effort": "low"}, "thinking": {"type": "disabled"}}
        self.assertNotIn("reasoning_effort", self.mk.anthropic_to_chat(off, []))
        notes = []
        self.assertNotIn("reasoning_effort", self.mk.anthropic_to_chat({**base, "output_config": {"effort": "x"}}, notes))
        self.assertEqual([k for k, _ in notes], ["anthropic-effort"])
        # (a level set by a message inside the conversation: the request's own stays)
        notes = []
        msgs = [*base["messages"], {"role": "system", "content": [], "output_config": {"effort": "low"}}]
        out = self.mk.anthropic_to_chat({**base, "messages": msgs, "output_config": {"effort": "medium"}}, notes)
        self.assertEqual((out["reasoning_effort"], out["messages"]), ("medium", base["messages"]))
        self.assertEqual([k for k, _ in notes], ["anthropic-message-effort"])

    def test_a_history_tool_call_name_that_is_not_a_string_is_a_400(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        for name in (5, ["x"], True):
            call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
            body = {"max_tokens": 2, "messages": [{"role": "user", "content": "hi"},
                                                  {"role": "assistant", "content": "", "tool_calls": [call]},
                                                  {"role": "tool", "tool_call_id": "c1", "content": "r"}]}
            status, data = _post(http_.port, "/v1/chat/completions", body)
            self.assertEqual(status, 400, data)
            self.assertIn("function name must be a string", json.loads(data)["error"]["message"])
        self.assertEqual(srv.counters()["requests_failed"], 0)

    def test_system_messages_inside_the_conversation(self) -> None:
        # (Claude Code 2.1 sends its reminders as a system message after the first user message)
        body = {"system": [{"type": "text", "text": "S"}], "messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "system", "content": [{"type": "text", "text": "reminder", "cache_control": {"type": "ephemeral"}}]},
            {"role": "system", "content": "plain"}]}
        m = self.mk.anthropic_to_chat(body)["messages"]
        self.assertEqual([x["role"] for x in m], ["system", "user", "system", "system"])
        self.assertEqual((m[2]["content"], m[3]["content"]), ("reminder", "plain"))
        notes = []
        m = self.mk.anthropic_to_chat(body, notes, mid_system=False)["messages"]  # (Qwen's templates)
        self.assertEqual([x["role"] for x in m], ["system", "user", "user", "user"])
        self.assertEqual({k for k, _ in notes}, {"anthropic-mid-system"})
        # the server asks its template once
        strict = ("{% for m in messages %}{% if m.role == 'system' and not loop.first %}"
                  "{{ raise_exception('System message must be at the beginning.') }}{% endif %}"
                  "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                  "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
        self.assertFalse(self.mk.takes_mid_system(self.mk.make_template(strict)))
        self.assertTrue(self.mk.takes_mid_system(self.mk.make_template(TEMPLATE)))
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        srv.template = self.mk.make_template(strict)
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("POST", "/v1/messages", json.dumps({**body, "max_tokens": 5}))
        r = c.getresponse()
        self.assertEqual((r.status, json.loads(r.read())["stop_reason"]), (200, "end_turn"))
        c.close()
        self.assertEqual((srv.mid_system, "anthropic-mid-system" in srv.warned), (False, True))

    def test_http(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["Hello", "."]))
        body = {"model": "m", "max_tokens": 20, "tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"},
                                                          {"type": "redacted_thinking", "data": "x"},
                                                          {"type": "mcp_tool_use", "id": "m", "name": "n", "input": {}}]}]}
        for path in ("/v1/messages", "/v1/messages", "/v1/messages/count_tokens"):
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
            c.request("POST", path, json.dumps(body))
            r = c.getresponse()
            o = json.loads(r.read())
            c.close()
            self.assertEqual(r.status, 200, o)
        self.assertEqual(o, {"input_tokens": len(srv.render(self.mk.anthropic_to_chat(body))[0])})
        self.assertTrue({"anthropic-tool-web_fetch_20250910", "anthropic-block-mcp_tool_use"} <= srv.warned)


class AnthropicApiTests(_HttpCase):
    """/v1/messages as Anthropic's API reference describes it, streamed and not"""

    THINK = TEMPLATE.replace("assistant\n{% endif %}",
                             "assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}")
    ASK = {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}

    def ask(self, pieces, body, path="/v1/messages", headers=None, method="POST"):
        """(status, headers, the JSON body or the stream's events) from a server whose model writes the pieces"""
        self.srv, http_ = self.serve(_ScriptEngine(pieces))
        self.srv.template = self.mk.make_template(self.THINK)
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, json.dumps(body) if body is not None else None, headers or {})
        r = c.getresponse()
        data = r.read().decode()
        if "event-stream" in r.headers["Content-Type"]:
            return r.status, r.headers, [json.loads(ln[6:]) for ln in data.split("\n") if ln.startswith("data: ")]
        return r.status, r.headers, json.loads(data)

    @staticmethod
    def blocks(events):
        """a stream's content blocks as an SDK rebuilds them"""
        out = []
        for e in events:
            if e["type"] == "content_block_start":
                out.append(dict(e["content_block"]))
            elif e["type"] == "content_block_delta":
                kind = e["delta"]["type"].removesuffix("_delta")
                out[e["index"]][kind] = e["delta"][kind] if kind == "signature" else out[e["index"]][kind] + e["delta"][kind]
        return out

    def test_a_thinking_block_is_signed(self) -> None:
        body = {**self.ASK, "thinking": {"type": "adaptive"}}
        pieces = ["\n", "Hm", "m.\n", "</think>", "\n\nFour"]
        whole = self.ask(pieces, body)[2]
        ev = self.ask(pieces, {**body, "stream": True})[2]
        self.assertEqual([(b["type"], b.get("thinking")) for b in whole["content"]], [("thinking", "Hmm."), ("text", None)])
        self.assertGreater(len(whole["content"][0]["signature"]), 20)
        self.assertEqual(self.blocks(ev), whole["content"])
        kinds = [e["delta"]["type"] if e["type"] == "content_block_delta" else e["type"] for e in ev]
        at = kinds.index("signature_delta")
        self.assertEqual((kinds.count("signature_delta"), kinds[at + 1], ev[at]["index"]), (1, "content_block_stop", 0))
        # cut inside its thinking: signed too
        cut = self.ask(["Hm", "m", " so"], {**body, "max_tokens": 2, "stream": True})[2]
        self.assertEqual([(b["type"], b["signature"] != "") for b in self.blocks(cut)], [("thinking", True)])
        # the block sent back: its text, whatever the signature is
        turn = [*self.ASK["messages"], {"role": "assistant", "content": whole["content"]}]
        self.assertEqual(self.mk.anthropic_to_chat({"messages": turn})["messages"][1],
                         {"role": "assistant", "content": "Four", "reasoning_content": "Hmm."})

    def test_stop_sequences_match_outside_the_thinking(self) -> None:
        text = "Say END here.\n</think>\n\nIt is END of it"
        body = {**self.ASK, "max_tokens": 200, "thinking": {"type": "adaptive"}, "stop_sequences": ["END"]}
        want = [("thinking", "Say END here."), ("text", "It is")]
        shown = lambda bs: [(b["type"], b.get("thinking", b.get("text"))) for b in bs]  # noqa: E731
        for n in (1, 2, 5, 11, len(text)):
            whole = self.ask(_pieces(text, n), body)[2]
            self.assertEqual((shown(whole["content"]), whole["stop_reason"], whole["stop_sequence"]),
                             (want, "stop_sequence", "END"), n)
            ev = self.ask(_pieces(text, n), {**body, "stream": True})[2]
            self.assertEqual((shown(self.blocks(ev)), ev[-2]["delta"]["stop_sequence"]), (want, "END"), n)
        # chat completions: in the thinking too, as llama-server
        chat = {**self.ASK, "stop": ["END"], "chat_template_kwargs": {"enable_thinking": True}}
        o = self.ask(_pieces(text), chat, "/v1/chat/completions")[2]["choices"][0]
        self.assertEqual((o["message"]["reasoning_content"].strip(), o["message"]["content"] or ""), ("Say", ""))

    def test_the_matcher_behind_a_mark_does_not_depend_on_the_pieces(self) -> None:
        for text, want in (("a END</think>b END c", "a END</think>b "), ("</thi END</think></think>END", "</thi END</think></think>"),
                           ("no mark END", "no mark END"), ("x</think>EN", "x</think>EN")):
            for n in range(1, len(text) + 1):
                m = self.mk.StopMatcher(["END"], "</think>")
                out = "".join(m.feed(p) for p in _pieces(text, n)) + m.feed("", final=True)
                self.assertEqual(out, want, (text, n))

    def test_max_tokens_0_processes_the_prompt_only(self) -> None:
        for think in ({}, {"thinking": {"type": "adaptive"}}):
            status, _, o = self.ask(["Hello"], {**self.ASK, **think, "max_tokens": 0})
            self.assertEqual((status, o["content"], o["stop_reason"], o["usage"]["output_tokens"]), (200, [], "max_tokens", 0), o)
            self.assertGreater(o["usage"]["input_tokens"], 0)
            self.assertTrue(any(c[0] == "prefill" for c in self.srv.eng.calls))
        for extra, name in (({"stream": True}, "stream"), ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "enabled"),
                            ({"output_config": {"format": {"type": "json_schema"}}}, "format")):
            status, _, o = self.ask(["Hello"], {**self.ASK, "max_tokens": 0, **extra})
            self.assertEqual((status, name in o["error"]["message"]), (400, True), o)
        for bad in (False, 0.0):  # (not the integer 0)
            self.assertEqual(self.ask(["Hello"], {**self.ASK, "max_tokens": bad})[0], 400)
        self.assertEqual(self.ask(["Hello"], {**self.ASK, "max_tokens": 0}, "/v1/chat/completions")[0], 400)

    def test_between_tools_is_no_thinking(self) -> None:
        out = self.mk.anthropic_to_chat({**self.ASK, "thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}, [])
        self.assertEqual((out["chat_template_kwargs"], "reasoning_effort" in out), ({"enable_thinking": False}, False))

    def test_a_thread_is_replayed_by_its_client(self) -> None:
        # (the SDKs' thread helper and tool runner: the new messages only, and all of them again on this error)
        self.assertEqual(self.ask(["ok"], {**self.ASK, "thread": {"type": "create"}})[0], 200)
        more = {**self.ASK, "thread": {"type": "continue", "previous_message_id": "msg_1"}}
        for path in ("/v1/messages", "/v1/messages/count_tokens"):
            for stream in (False, True):
                status, _, o = self.ask(["ok"], {**more, "stream": stream}, path)
                self.assertEqual((status, o["error"]["type"], o["error"]["details"]),
                                 (404, "not_found_error", {"error_code": "thread_not_found"}))
        self.assertEqual(self.srv.counters()["requests_failed"], 0)

    def test_a_threads_404_is_routine(self) -> None:
        """one for each later turn: a request, but not a bad one, and none of the refusals the console shows a minute"""
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        more = {**self.ASK, "thread": {"type": "continue", "previous_message_id": "msg_1"}}
        lines = []
        with mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))), \
                mock.patch.object(self.mk, "REFUSAL_LINES", 2):
            for path in ("/v1/messages", "/v1/messages/count_tokens") * 2:
                self.assertEqual(_post(http_.port, path, more)[0], 404)
            self.assertEqual(lines, [])
            self.assertEqual({k: srv.counters()[k] for k in ("requests", "requests_bad", "requests_failed")},
                             {"requests": 2, "requests_bad": 0, "requests_failed": 0})
            self.assertEqual(_post(http_.port, "/v1/messages", {**self.ASK, "messages": 5})[0], 400)  # (a real refusal)
        self.assertEqual((sum(" 400: messages" in ln for ln in lines), srv.counters()["requests_bad"]), (1, 1), lines)

    def test_every_answer_has_a_request_id(self) -> None:
        for body in (self.ASK, {**self.ASK, "stream": True}, {**self.ASK, "messages": 5}):
            status, headers, o = self.ask(["ok"], body)
            self.assertRegex(headers["request-id"], r"^req_[0-9a-f]{32}$")
            if status == 400:
                self.assertEqual(o["request_id"], headers["request-id"])
        status, headers, o = self.ask(["ok"], {}, "/v1/messages/batches")  # (refused before its body is read)
        self.assertEqual((status, o["request_id"]), (404, headers["request-id"]))
        self.assertIsNone(self.ask(["ok"], self.ASK, "/v1/chat/completions")[1]["request-id"])
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        ids = set()
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)  # (one connection, an id for each request)
        self.addCleanup(c.close)
        for _ in range(2):
            c.request("POST", "/v1/messages", json.dumps(self.ASK))
            r = c.getresponse()
            r.read()
            ids.add(r.headers["request-id"])
        self.assertEqual(len(ids), 2)

    def test_usage_and_the_fields_that_are_always_there(self) -> None:
        body = {**self.ASK, "thinking": {"type": "adaptive"}}
        pieces = ["Hm", "m", "</think>", "Four"]
        whole = self.ask(pieces, body)[2]
        ev = self.ask(pieces, {**body, "stream": True})[2]
        self.assertEqual(whole["usage"], ev[-2]["usage"])
        self.assertEqual((whole["usage"]["output_tokens"], whole["usage"]["output_tokens_details"]), (5, {"thinking_tokens": 3}))
        for o in (whole, ev[0]["message"], ev[-2]["delta"]):
            self.assertEqual((o["stop_details"], o["container"]), (None, None))

    def test_the_models_api(self) -> None:
        v = {"anthropic-version": "2023-06-01"}
        status, headers, o = self.ask([], None, "/v1/models?limit=20", v, "GET")
        m = o["data"][0]
        self.assertEqual((status, len(o["data"]), o["has_more"], o["first_id"], o["last_id"]), (200, 1, False, m["id"], m["id"]))
        self.assertEqual((m["type"], m["id"], m["max_input_tokens"]), ("model", self.srv.model_id, 4096))
        self.assertRegex(m["created_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        caps = m["capabilities"]
        self.assertEqual((caps["image_input"], caps["thinking"]["types"]["adaptive"], caps["effort"]["xhigh"]),
                         ({"supported": False}, {"supported": True}, {"supported": True}))
        self.assertTrue(headers["request-id"])
        status, _, one = self.ask([], None, f"/v1/models/{m['id']}", v, "GET")
        self.assertEqual((status, one["id"], one["capabilities"]), (200, m["id"], caps))
        status, _, o = self.ask([], None, "/v1/models/claude%2Dx", v, "GET")
        self.assertEqual((status, o["type"], o["error"]["type"], "claude-x" in o["error"]["message"]),
                         (404, "error", "not_found_error", True))
        self.assertEqual(self.ask([], None, "/v1/models", None, "GET")[2]["object"], "list")  # (OpenAI's shape)
        # the page past the one model, and the lifecycle stages it is not in, are empty
        mid = m["id"]
        for query, n in ((f"after_id={mid}", 0), (f"before_id={mid}&limit=1", 0), ("lifecycle[]=retired", 0),
                         ("lifecycle%5B%5D=retired&lifecycle%5B%5D=deprecated", 0), ("lifecycle[]=retired&lifecycle[]=active", 1),
                         ("after_id=claude-x", 1), ("after_id=", 1), (f"after_id={mid}&lifecycle[]=active", 0)):
            status, _, o = self.ask([], None, "/v1/models?" + query, v, "GET")
            ends = mid if n else None
            self.assertEqual((status, [d["id"] for d in o["data"]], o["has_more"], o["first_id"], o["last_id"]),
                             (200, [mid] * n, False, ends, ends), query)


def _post(port, path, body, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request("POST", path, json.dumps(body) if not isinstance(body, bytes) else body, headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


class TextPartTests(_HttpCase):
    """text-only part lists (Claude Code's text blocks, Codex's input_text parts, AI-SDK clients' text parts) are joined
    by newlines, as with images and as llama-server joins them: never run together; the count routes count that prompt"""

    PARTS = [{"type": "text", "text": "<system-reminder>r</system-reminder>"}, {"type": "text", "text": "do it"}]
    JOINED = "<|im_start|>user\n<system-reminder>r</system-reminder>\ndo it<|im_end|>"

    def fed(self, srv):
        """the prompt the engine got (the test tokenizer: one token per character)"""
        n = next(c[2] for c in srv.eng.calls if c[0] == "prefill")
        return "".join(map(chr, srv.eng.seq[:n]))

    def check(self, path, count_path, body):
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        status, data = _post(http_.port, path, body)
        self.assertEqual(status, 200, data)
        prompt = self.fed(srv)
        self.assertIn(self.JOINED, prompt)
        status, data = _post(http_.port, count_path, body)
        self.assertEqual((status, json.loads(data)["input_tokens"]), (200, len(prompt)))
        return srv, http_, prompt

    def test_openai_text_parts(self) -> None:
        body = {"messages": [{"role": "user", "content": self.PARTS}], "max_tokens": 2}
        srv, http_, prompt = self.check("/v1/chat/completions", "/v1/chat/completions/input_tokens", body)
        self.assertEqual(json.loads(_post(http_.port, "/apply-template", body)[1])["prompt"], prompt)
        srv.template = self.mk.make_template((ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(encoding="utf-8"))
        self.assertIn(self.JOINED, srv.render(body)[0])  # (Qwen3.8's template too: it would run a list's parts together)

    def test_anthropic_text_blocks(self) -> None:
        self.check("/v1/messages", "/v1/messages/count_tokens",
                   {"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": self.PARTS}]})

    def test_responses_input_text_parts(self) -> None:
        parts = [{"type": "input_text", "text": p["text"]} for p in self.PARTS]
        self.check("/v1/responses", "/v1/responses/input_tokens",
                   {"max_output_tokens": 2, "input": [{"type": "message", "role": "user", "content": parts}]})


class RequestTypeTests(_HttpCase):
    """a field of the wrong type is a 400, never a 500 (a sweep of odd values over valid chat, Anthropic and Responses
    bodies through what a generation request runs before the engine), and the count routes refuse what the generation
    routes refuse"""

    CHAT = {"model": "m", "max_tokens": 5, "temperature": 0.5, "stop": ["x"], "modalities": ["text"], "tools": TOOLS,
            "tool_choice": "auto", "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                         {"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": [{
                             "id": "c", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
                         {"role": "tool", "tool_call_id": "c", "content": "r"}]}
    ANTHROPIC = {"model": "m", "max_tokens": 5, "system": [{"type": "text", "text": "S"}], "stop_sequences": ["x"],
                 "thinking": {"type": "enabled", "budget_tokens": 100}, "output_config": {"effort": "low"},
                 "tool_choice": {"type": "auto"}, "chat_template_kwargs": {"preserve_thinking": True},
                 "tools": [{"name": "read_file", "description": "d", "input_schema": {"type": "object"}}],
                 "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                              {"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}, {
                                  "type": "tool_use", "id": "t", "name": "read_file", "input": {"path": "a"}}]},
                              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "r"}]}]}
    RESPONSES = {"model": "m", "instructions": "S", "max_output_tokens": 5, "tool_choice": "auto",
                 "reasoning": {"effort": "low", "summary": "auto"}, "text": {"format": {"type": "text"}},
                 "include": ["reasoning.encrypted_content"], "chat_template_kwargs": {},
                 "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object"}},
                           {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "spawn"}]}],
                 "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                           {"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}]},
                           {"type": "function_call", "call_id": "c", "name": "read_file", "arguments": "{}"},
                           {"type": "function_call_output", "call_id": "c", "output": "r"}]}
    ODD = (None, True, False, 0, 1, -1, 2.5, 2 ** 70, float("nan"), float("inf"), "", "x", [], [1], ["x"], [None], [[]],
           [{}], {}, {"type": 5}, {"a": [1]})
    FIELDS = ("audio", "modalities", "n", "logprobs", "top_logprobs", "logit_bias", "response_format", "samplers", "id_slot",
              "t_max_predict_ms", "reasoning_format", "seed", "top_k", "top_p", "min_p", "presence_penalty",
              "frequency_penalty", "repetition_penalty", "parallel_tool_calls", "output_config", "thinking", "text",
              "reasoning", "include", "previous_response_id", "stream", "metadata", "mcp_servers", "system")

    def pipeline(self, srv, kind, body):
        mk = self.mk
        chat = (mk.anthropic_to_chat(body, []) if kind == "anthropic" else mk.responses_to_chat(body, [])[0]
                if kind == "responses" else body)
        mk.check_params(chat)
        srv.render(chat)
        srv.sampling_params(chat)
        mk.stop_strings(chat.get("stop"))

    @staticmethod
    def paths(x, at=()):
        """every key / index path into x (3 levels)"""
        items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()
        for k, v in items:
            yield at + (k,)
            if len(at) < 3:
                yield from RequestTypeTests.paths(v, at + (k,))

    def test_odd_values_are_400s(self) -> None:
        srv = base_srv = self.serve(_ScriptEngine(["ok"]))[0]
        srv.template = self.mk.make_template((ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(encoding="utf-8"))
        fails, n = [], 0
        for kind, valid in (("chat", self.CHAT), ("anthropic", self.ANTHROPIC), ("responses", self.RESPONSES)):
            self.pipeline(base_srv, kind, json.loads(json.dumps(valid)))
            for path in list(self.paths(valid)) + [(k,) for k in self.FIELDS]:
                for v in self.ODD:
                    body = json.loads(json.dumps(valid))
                    at = body
                    for k in path[:-1]:
                        at = at[k]
                    at[path[-1]] = v
                    n += 1
                    try:
                        self.pipeline(srv, kind, body)
                    except self.mk.BadRequest:
                        pass
                    except Exception as e:  # noqa: BLE001
                        fails.append((kind, path, v, f"{type(e).__name__}: {e}"))
        self.assertGreater(n, 3000)
        self.assertEqual(fails, [])

    def test_the_four_fields_over_http(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        user = [{"role": "user", "content": "hi"}]
        for path, body, field in (
                ("/v1/chat/completions", {"messages": user, "modalities": True}, "modalities"),
                ("/v1/messages", {"max_tokens": 5, "messages": user, "output_config": {"effort": []}}, "effort"),
                ("/v1/messages", {"max_tokens": 5, "messages": user, "chat_template_kwargs": "x"}, "chat_template_kwargs"),
                ("/v1/responses", {"input": "hi", "tools": [{"type": "namespace", "name": "n", "tools": 1}]}, "namespace")):
            status, data = _post(http_.port, path, body)
            self.assertEqual(status, 400, data)
            self.assertIn(field, data.decode())
        self.assertEqual(srv.counters()["requests_failed"], 0)

    def test_count_routes_refuse_what_generation_refuses(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        user = [{"role": "user", "content": "hi"}]
        cases = {("/v1/chat/completions", "/v1/chat/completions/input_tokens"): [
                     {"messages": user, "n": 2}, {"messages": user, "logprobs": True}, {"messages": user, "tools": {}},
                     {"messages": user, "chat_template_kwargs": []}, {"messages": user, "modalities": 1}],
                 ("/v1/messages", "/v1/messages/count_tokens"): [
                     {"max_tokens": 5, "messages": user, "tools": [{"name": "t", "input_schema": "oops"}]},
                     {"max_tokens": 5, "messages": user, "tool_choice": {"type": "any"}},
                     {"max_tokens": 5, "messages": user, "chat_template_kwargs": []},
                     {"max_tokens": 5, "messages": user, "output_config": {"effort": {}}}],
                 ("/v1/responses", "/v1/responses/input_tokens"): [
                     {"input": "hi", "top_logprobs": 3}, {"input": "hi", "chat_template_kwargs": []},
                     {"input": "hi", "text": {"format": {"type": "json_object"}}}, {"input": "hi", "tool_choice": "required"},
                     {"input": "hi", "tools": [{"type": "namespace", "name": "n", "tools": True}]}]}
        for (gen, count), bodies in cases.items():
            for body in bodies:
                self.assertEqual(_post(http_.port, gen, body)[0], 400, (gen, body))
                status, data = _post(http_.port, count, body)
                self.assertEqual(status, 400, (count, body, data))
            ok = {"input": "hi"} if "responses" in gen else {"max_tokens": 5, "messages": user}
            self.assertEqual(_post(http_.port, count, ok)[0], 200)


class CutCharacterTests(_HttpCase):
    """a reply cut by max_tokens inside a character whose bytes span tokens (byte-fallback pieces) ends before that
    character: no U+FFFD for bytes the model never finished"""

    BODY = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}}

    def reply(self, raw, **kw):
        eng = _ScriptEngine([])
        eng.pieces = list(raw)
        srv, http_ = self.serve(eng)
        srv.template = self.mk.make_template((ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(encoding="utf-8"))
        status, data = _post(http_.port, "/v1/chat/completions", {**self.BODY, **kw})
        self.assertEqual(status, 200, data)
        if not kw.get("stream"):
            return json.loads(data)["choices"][0]["message"]["content"]
        events = [json.loads(ln[6:]) for ln in data.decode().split("\n") if ln.startswith("data: {")]
        return "".join(e["choices"][0]["delta"].get("content") or "" for e in events if e.get("choices"))

    def test_the_cut_character_is_dropped(self) -> None:
        for raw, whole in (([b"ok \xf0\x9f", b"\x98\x80 done"], "ok \U0001F600 done"),
                           ([b"ok \xe2", b"\x82\xac done"], "ok \u20ac done")):
            self.assertEqual(self.reply(raw, max_tokens=8), whole)
            for stream in (False, True):
                self.assertEqual(self.reply(raw, max_tokens=1, stream=stream).rstrip(), "ok", (raw, stream))


class ContextOverflowTests(_HttpCase):
    """a prompt longer than the context: llama-server's exceed_context_size_error with n_prompt_tokens / n_ctx, and
    Anthropic's 'prompt is too long' on /v1/messages; streams too (the error comes before the stream starts)"""

    def test_openai_and_anthropic_shapes(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]), ctx=100)
        msgs = [{"role": "user", "content": "x" * 100}]
        n = len(srv.render({"messages": msgs})[0])  # (a character tokenizer)
        for stream in (False, True):
            status, data = _post(http_.port, "/v1/chat/completions", {"messages": msgs, "stream": stream})
            self.assertEqual((status, json.loads(data)), (400, {"error": {
                "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": n, "n_ctx": 100,
                "message": f"request ({n} tokens) exceeds the available context size (100 tokens), try increasing it"}}))
            status, data = _post(http_.port, "/v1/messages", {"max_tokens": 5, "messages": msgs, "stream": stream})
            n_a = len(srv.render(self.mk.anthropic_to_chat({"messages": msgs}))[0])
            o = json.loads(data)
            self.assertTrue(o.pop("request_id"))
            self.assertEqual((status, o), (400, {"type": "error", "error": {
                "type": "invalid_request_error", "message": f"prompt is too long: {n_a} tokens > 83 maximum",
                "n_prompt_tokens": n_a, "n_ctx": 100}}))
        # (the largest prompt that runs: 83 tokens, 16 left for the reply)
        over = len(srv.render({"messages": [{"role": "user", "content": ""}]})[0])
        fit = [{"role": "user", "content": "x" * (83 - over)}]
        status, data = _post(http_.port, "/v1/chat/completions", {"messages": fit})
        self.assertEqual(status, 200, data)
        status, data = _post(http_.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": fit[0]["content"] + "x"}]})
        self.assertEqual(json.loads(data)["error"]["n_prompt_tokens"], 84)
        # other 400s keep their type, with llama-server's code field
        status, data = _post(http_.port, "/v1/chat/completions", {"messages": msgs, "n": 2})
        self.assertEqual((status, json.loads(data)["error"]["code"], json.loads(data)["error"]["type"]), (400, 400, "invalid_request_error"))

    def test_images_stop_at_the_context(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]), ctx=48)
        lib = _FakeVisionLib()  # (each image: 2 x 2 = 4 tokens + start / end)
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max = lib, 1, {}, 8
        srv.vision, srv.vis_start, srv.vis_end, srv.img_pad = v, 1001, 1002, 1003
        parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"i%d" % i).decode()}}
                 for i in range(8)]
        status, data = _post(http_.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": parts}]})
        err = json.loads(data)["error"]
        self.assertEqual((status, err["type"], err["n_ctx"]), (400, "exceed_context_size_error", 48))
        self.assertTrue(err["message"].startswith(f"request (at least {err['n_prompt_tokens']} tokens)"), err)
        self.assertLess(len(lib.freed) + len(lib.live), 8)  # (stopped decoding images)

    def _stop(self, http_, path, body):
        """(finish_reason or stop_reason, output tokens) of a reply, streamed or not"""
        status, data = _post(http_.port, path, body)
        self.assertEqual(status, 200, data)
        if body.get("stream"):
            evs = [json.loads(ln[6:]) for ln in data.decode().split("\n") if ln.startswith("data: {")]
            if path == "/v1/messages":
                d = next(e for e in evs if e["type"] == "message_delta")
                return d["delta"]["stop_reason"], d["usage"]["output_tokens"]
            return [c["finish_reason"] for e in evs for c in e.get("choices") or [] if c["finish_reason"]][-1], None
        o = json.loads(data)
        if path == "/v1/messages":
            return o["stop_reason"], o["usage"]["output_tokens"]
        return o["choices"][0]["finish_reason"], o["usage"]["completion_tokens"]

    def test_a_reply_cut_by_the_context(self) -> None:
        """the context ends the reply before its max_tokens: /v1/messages says model_context_window_exceeded (streamed
        and not); max_tokens reached first, or at the same token: max_tokens; the OpenAI routes say length either way"""
        srv, http_ = self.serve(_ScriptEngine([], eog=False), ctx=100)  # (filler tokens, no end)
        msgs = [{"role": "user", "content": "hi"}]
        room = 100 - len(srv.render(self.mk.anthropic_to_chat({"messages": msgs}))[0]) - self.mk.ContextOverflow.RESERVE
        for stream in (False, True):
            for extra, want in (({"max_tokens": room + 50}, ("model_context_window_exceeded", room)),
                                ({}, ("model_context_window_exceeded", room)),  # (Anthropic's default 4096)
                                ({"max_tokens": room}, ("max_tokens", room)),
                                ({"max_tokens": room - 1}, ("max_tokens", room - 1))):
                body = {"messages": msgs, "stream": stream, **extra}
                self.assertEqual(self._stop(http_, "/v1/messages", body), want, (stream, extra))
            for extra in ({"max_tokens": 500}, {}, {"max_tokens": 3}):
                body = {"messages": msgs, "stream": stream, **extra}
                self.assertEqual(self._stop(http_, "/v1/chat/completions", body)[0], "length", (stream, extra))

    def test_an_engine_cycle_with_no_room_is_the_context(self) -> None:
        class Full(_ScriptEngine):  # (the engine's cycle gives nothing: its context, or its slot's, is full)
            def prefill(self, *a, **kw):
                self.cycles = 0
                return super().prefill(*a, **kw)

            def step(self):
                return [] if self.cycles >= 2 else super().step()
        srv, http_ = self.serve(Full([], eog=False))
        msgs = [{"role": "user", "content": "hi"}]
        for stream in (False, True):
            body = {"messages": msgs, "stream": stream, "max_tokens": 10}
            self.assertEqual(self._stop(http_, "/v1/messages", body), ("model_context_window_exceeded", 5), stream)
            self.assertEqual(self._stop(http_, "/v1/chat/completions", body)[0], "length", stream)
            body["max_tokens"] = 5  # (max_tokens reached at the same token)
            self.assertEqual(self._stop(http_, "/v1/messages", body), ("max_tokens", 5), stream)


THINK = TEMPLATE.replace("assistant\n{% endif %}", "assistant\n{% if enable_thinking %}<think>\n{% endif %}{% endif %}")


class CallInsideThinkingTests(_HttpCase):
    """a reply the model ends inside its thinking, right after complete calls to offered functions, returns those calls; a
    call the model drafts there and goes on from never runs"""

    CALL = _call("write", path="/tmp/a", content="x\ny", mode=3)
    ARGS = {"path": "/tmp/a", "content": "x\ny", "mode": 3}

    def setUp(self):
        self.lines = []
        p = mock.patch.object(self.mk, "log", lambda *a: self.lines.append(" ".join(map(str, a))))
        p.start()
        self.addCleanup(p.stop)

    def _serve(self, text, **kw):
        srv, http_ = self.serve(_ScriptEngine(_pieces(text), **kw))
        srv.template = self.mk.make_template(TEMPLATE.replace("assistant\n{% endif %}", "assistant\n<think>\n{% endif %}"))
        return http_

    def _chat(self, http_, **extra):
        """[(reasoning, content, calls as (name, arguments), finish)]: not streamed, streamed"""
        body = {"messages": [{"role": "user", "content": "go"}], "tools": WRITE, "max_tokens": 900, **extra}
        status, data = http_.post(body)
        self.assertEqual(status, 200, data)
        c = json.loads(data)["choices"][0]
        m, out = c["message"], []
        out.append((m.get("reasoning_content") or "", m["content"] or "",
                    [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in m.get("tool_calls") or []],
                    c["finish_reason"]))
        _, events = _sse(http_.raw(_request({**body, "stream": True}), until=b"0\r\n\r\n"))
        self.assertEqual(events[-1], b"[DONE]")
        ch = [c for e in events[:-1] for c in json.loads(e)["choices"]]
        calls, _ = _accumulate([t for c in ch for t in c["delta"].get("tool_calls") or []])
        out.append(("".join(c["delta"].get("reasoning_content") or "" for c in ch).strip(),
                    "".join(c["delta"].get("content") or "" for c in ch),
                    [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in calls],
                    [c["finish_reason"] for c in ch if c["finish_reason"]][-1]))
        return out

    def test_the_call_a_reply_ends_with(self) -> None:
        for text in ("Need the file.\n\n" + self.CALL, self.CALL + "\n \n",
                     # (an earlier draft, a quoted tag and a call left open are not it)
                     "First " + _call("write", path="/draft") + " no, that is wrong. A `<tool_call>` tag. " + self.CALL,
                     "<tool_call>\n<function=write>\n" + self.CALL):
            self.lines.clear()
            for got in self._chat(self._serve(text)):
                self.assertEqual(got, (text.strip(), "", [("write", self.ARGS)], "tool_calls"), text)
            self.assertEqual(sum("ended its reply inside its thinking, right after a complete call to write: returned as a "
                                 "tool call" in ln for ln in self.lines), 2, self.lines)

    # (text the reply ends with, the paths of the calls returned, how many complete calls right before them are not)
    ONE, TWO = _call("write", path="/one"), _call("write", path="/two")
    QUOTES = _call("write", path="/doc", content="like <tool_call>\n<function=write>\n<parameter=path>\n/tmp/b")
    ENDS = ((ONE + "\n" + TWO, ["/one", "/two"], 0), (ONE + TWO + " \n" + ONE + "\n\n", ["/one", "/two", "/one"], 0),
            # (a draft the thinking went on from)
            (ONE + "\nNo.\n" + TWO, ["/two"], 0), (TWO + "\nNo.\n" + ONE + "\n" + TWO, ["/one", "/two"], 0),
            # (the row of returned calls starts behind one to a function that was not offered, or one with two readings)
            (_call("unknown") + "\n" + ONE + "\n" + TWO, ["/one", "/two"], 1), (ONE + "\n" + QUOTES + "\n" + TWO, ["/two"], 2),
            # (several in one <tool_call>, one of them with a doubled </parameter>)
            (_row(ONE, TWO), ["/one", "/two"], 0), (_row(_call("unknown"), ONE) + _row(TWO, ONE), ["/one", "/two", "/one"], 1),
            (ONE + _row(_call("write", path="/two\n</parameter>"), ONE), ["/one", "/two", "/one"], 0),
            (_row(ONE, _call("unknown")) + TWO, ["/two"], 2), (_row(ONE, _call("unknown")), [], 0),
            # (the last one decides whether there is any)
            (ONE + "\n" + _call("unknown"), [], 0), (ONE + "\n" + QUOTES, [], 0), (ONE + "\n" + TWO + ".", [], 0),
            (ONE + "\n" + TWO[:-1], [], 0), (ONE + "\n" + TWO + "\n<tool_call>", [], 0))

    def test_all_the_calls_a_reply_ends_with(self) -> None:
        """however the text is cut in two, streamed or not"""
        for text, paths, before in self.ENDS:
            text = "Go.\n" + text
            for one in (False, True):
                for i in range(1, len(text)):
                    for stream in (False, True):
                        p = self.mk.OutputParser(True, WRITE, calls=stream, one=one)
                        evs = p.feed(text[:i]) + p.feed(text[i:]) + p.feed("", final=True, ended=True)
                        at = (text, one, i, stream)
                        self.assertEqual([json.loads(c["function"]["arguments"])["path"] for c in p.calls], paths, at)
                        self.assertEqual((p.late, p.late_before, p.broken), (len(paths), before, 0), at)
                        self.assertEqual("".join(t for k, t in evs if k == "reasoning"), text, at)
                        sent, _ = _accumulate([t for k, t in evs if k == "tool_call"])
                        self.assertEqual([(c["id"], c["function"]) for c in sent], [
                            (c["id"], c["function"]) for c in (p.calls[:1] if one else p.calls) if stream], at)

    def test_the_console_says_what_was_returned(self) -> None:
        says = "the model ended its reply inside its thinking, right after "
        for (text, paths, before), want in zip(self.ENDS, (
                "2 complete calls (write, write): returned as tool calls", "3 complete calls (write, write, write): returned as tool calls",
                "a complete call to write: returned as a tool call", "2 complete calls (write, write): returned as tool calls",
                "2 complete calls (write, write): returned as tool calls; not returned, so not run: 1 complete call right before",
                "a complete call to write: returned as a tool call; not returned, so not run: 2 complete calls right before")):
            for one in (False, True):
                self.lines.clear()
                for got in self._chat(self._serve("Go.\n" + text), **({"parallel_tool_calls": False} if one else {})):
                    self.assertEqual(([c[1]["path"] for c in got[2]], got[3]), (paths[:1] if one else paths, "tool_calls"), text)
                first = one and len(paths) > 1
                late = [ln for ln in self.lines if says in ln]
                line = want.replace("returned as tool calls", "the first returned as a tool call") if first else want
                self.assertEqual([ln.split(says)[1] for ln in late], [line] * 2, self.lines)
                self.assertEqual(sum(f"dropped {len(paths) - 1} complete tool call" in ln for ln in self.lines), 2 * first)

    def test_a_draft_never_runs(self) -> None:
        for text in (self.CALL + "\nNo, wrong path.", self.CALL + ".", self.CALL + "\n```", self.CALL + "\n</thi",
                     self.CALL[:-len("\n</tool_call>")], self.CALL[:-1], self.CALL + "\n" + self.CALL[:60],
                     _call("other", path="/tmp/a"),  # (not offered)
                     # two readings: a value that ends in a quoted call, a draft left open inside a value
                     _call("write", path="/doc", content="like <tool_call>\n<function=write>\n<parameter=path>\n/tmp/b"),
                     "<tool_call>\n<function=write>\n<parameter=path>\n/draft, no:\n" + self.CALL):
            for got in self._chat(self._serve(text)):
                self.assertEqual(got, (text.strip(), "", [], "stop"), text)
        # </think> comes: the draft before it is reasoning, whatever follows
        for after, content, calls, finish in (("", "", [], "stop"), ("\n\nDone.", "Done.", [], "stop"),
                                              ("\n\n" + _call("write", path="/b"), "", [("write", {"path": "/b"})], "tool_calls")):
            for got in self._chat(self._serve("Hm.\n" + self.CALL + "\n</think>" + after)):
                self.assertEqual(got, (("Hm.\n" + self.CALL).strip(), content, calls, finish), after)
        self.assertFalse([ln for ln in self.lines if "inside its thinking" in ln], self.lines)

    def test_only_the_model_ends_the_reply(self) -> None:
        n = len(_pieces(self.CALL))
        for got in self._chat(self._serve(self.CALL, eog=False), max_tokens=n):  # (cut right after the call)
            self.assertEqual(got, (self.CALL, "", [], "length"))
        for got in self._chat(self._serve(self.CALL + "\nWait, no.", eog=False), stop=["\nWait"]):
            self.assertEqual(got, (self.CALL, "", [], "stop"))
        for got in self._chat(self._serve(self.CALL), tool_choice="none"):
            self.assertEqual(got, (self.CALL, "", [], "stop"))
        for got in self._chat(self._serve(self.CALL), parallel_tool_calls=False):
            self.assertEqual(got, (self.CALL, "", [("write", self.ARGS)], "tool_calls"))
        # the thinking inline in the content: there as generated, and the call
        for got in self._chat(self._serve(self.CALL), reasoning_format="none"):
            self.assertEqual(got, ("", "<think>\n" + self.CALL, [("write", self.ARGS)], "tool_calls"))

    def test_anthropic_and_responses(self) -> None:
        http_ = self._serve("Need it.\n" + self.CALL)

        def post(path, body, stream):
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
            c.request("POST", path, json.dumps({**body, "stream": stream}), {"Content-Type": "application/json"})
            data = c.getresponse().read().decode()
            c.close()
            return [json.loads(ln[6:]) for ln in data.split("\n") if ln.startswith("data: ")] if stream else json.loads(data)
        params = WRITE[0]["function"]["parameters"]
        body = {"model": "m", "max_tokens": 900, "messages": [{"role": "user", "content": "go"}],
                "tools": [{"name": "write", "input_schema": params}]}
        o = post("/v1/messages", body, False)
        self.assertEqual([b["type"] for b in o["content"]], ["thinking", "tool_use"])
        self.assertEqual((o["content"][0]["thinking"], o["content"][1]["input"], o["stop_reason"]),
                         ("Need it.\n" + self.CALL, self.ARGS, "tool_use"))
        ev = post("/v1/messages", body, True)
        self.assertEqual([e["content_block"]["type"] for e in ev if e["type"] == "content_block_start"], ["thinking", "tool_use"])
        self.assertEqual(json.loads("".join(e["delta"].get("partial_json", "") for e in ev if e["type"] == "content_block_delta")),
                         self.ARGS)
        self.assertEqual([e["delta"]["stop_reason"] for e in ev if e["type"] == "message_delta"], ["tool_use"])
        body = {"model": "m", "input": "go", "tools": [{"type": "function", "name": "write", "parameters": params}]}
        for o in (post("/v1/responses", body, False), post("/v1/responses", body, True)[-1]["response"]):
            self.assertEqual((o["status"], [i["type"] for i in o["output"]]), ("completed", ["reasoning", "function_call"]))
            self.assertEqual((o["output"][0]["content"][0]["text"], json.loads(o["output"][1]["arguments"])),
                             ("Need it.\n" + self.CALL, self.ARGS))

    def test_all_of_them_on_each_api(self) -> None:
        text = "Need both.\n" + self.ONE + "\n" + self.TWO
        params = WRITE[0]["function"]["parameters"]
        chat = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 900}
        for n in (1, 3, 40, len(text)):
            srv, http_ = self.serve(_ScriptEngine(_pieces(text, n)))
            srv.template = self.mk.make_template(TEMPLATE.replace("assistant\n{% endif %}", "assistant\n<think>\n{% endif %}"))
            for one, want in ((False, ["/one", "/two"]), (True, ["/one"])):
                off = {"parallel_tool_calls": False} if one else {}
                for got in self._chat(http_, **off):
                    self.assertEqual(got, (text, "", [("write", {"path": p}) for p in want], "tool_calls"), n)
                body = {**chat, "tools": [{"name": "write", "input_schema": params}],
                        **({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}} if one else {})}
                o = json.loads(_post(http_.port, "/v1/messages", body)[1])
                self.assertEqual([(b["type"], b.get("input")) for b in o["content"]],
                                 [("thinking", None)] + [("tool_use", {"path": p}) for p in want], n)
                ev = [json.loads(ln[6:]) for ln in _post(http_.port, "/v1/messages", {**body, "stream": True})[1].decode().split("\n")
                      if ln.startswith("data: ")]
                sent = {}
                for e in ev:
                    if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                        sent[e["index"]] = sent.get(e["index"], "") + e["delta"]["partial_json"]
                self.assertEqual({i: json.loads(t) for i, t in sent.items()}, {i + 1: {"path": p} for i, p in enumerate(want)}, n)
                self.assertEqual({o["stop_reason"], *(e["delta"]["stop_reason"] for e in ev if e["type"] == "message_delta")}, {"tool_use"})
                body = {"input": "go", "tools": [{"type": "function", "name": "write", "parameters": params}], **off}
                last = [json.loads(ln[6:]) for ln in _post(http_.port, "/v1/responses", {**body, "stream": True})[1].decode().split("\n")
                        if ln.startswith("data: ")][-1]["response"]
                for o in (json.loads(_post(http_.port, "/v1/responses", body)[1]), last):
                    self.assertEqual([(i["type"], i.get("arguments")) for i in o["output"]],
                                     [("reasoning", None)] + [("function_call", json.dumps({"path": p})) for p in want], n)


class ReasoningFormatTests(_HttpCase):
    """--reasoning-format / reasoning_format (auto = deepseek, the default), --chat-template-kwargs
    defaults under the request's"""

    PIECES = ["Hmm", ".</think>", "\n\nFour"]

    def _chat(self, http_, body, stream):
        body = {"messages": [{"role": "user", "content": "2+2?"}], "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 50, **body}
        if not stream:
            status, data = http_.post(body)
            self.assertEqual(status, 200, data)
            m = json.loads(data)["choices"][0]["message"]
            return m.get("content"), m.get("reasoning_content")
        _, events = _sse(http_.raw(_request({**body, "stream": True}), until=b"0\r\n\r\n"))
        deltas = [c["delta"] for e in events[:-1] for c in json.loads(e)["choices"]]
        return ("".join(d.get("content") or "" for d in deltas),
                "".join(d.get("reasoning_content") or "" for d in deltas) or None)

    def test_formats(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(self.PIECES))
        srv.template = self.mk.make_template(THINK)
        inline = "<think>\nHmm.</think>\n\nFour"
        want = {None: {False: ("Four", "Hmm."), True: ("Four", "Hmm.")},
                "auto": {False: ("Four", "Hmm."), True: ("Four", "Hmm.")},
                "deepseek": {False: ("Four", "Hmm."), True: ("Four", "Hmm.")},
                "none": {False: (inline, None), True: (inline, None)},
                "deepseek-legacy": {False: (inline, "Hmm."), True: (inline, None)}}
        for fmt, by_stream in want.items():
            for stream, w in by_stream.items():
                body = {} if fmt is None else {"reasoning_format": fmt}
                self.assertEqual(self._chat(http_, body, stream), w, (fmt, stream))
        # the server's default; a request's own wins; thinking off: nothing to keep inline
        srv.args.reasoning_format = "none"
        self.assertEqual(self._chat(http_, {}, False), (inline, None))
        self.assertEqual(self._chat(http_, {"reasoning_format": "auto"}, True), ("Four", "Hmm."))
        self.assertEqual(self._chat(http_, {"chat_template_kwargs": {"enable_thinking": False}}, False)[1], None)
        # Anthropic replies keep their thinking blocks
        c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=10)
        c.request("POST", "/v1/messages", json.dumps({"max_tokens": 50, "thinking": {"type": "enabled", "budget_tokens": 1024},
                                                     "messages": [{"role": "user", "content": "2+2?"}]}))
        o = json.loads(c.getresponse().read())
        c.close()
        self.assertEqual([b["type"] for b in o["content"]], ["thinking", "text"])
        status, data = http_.post({"messages": [{"role": "user", "content": "x"}], "reasoning_format": "raw"})
        self.assertEqual((status, json.loads(data)["error"]["message"].split(":")[0]), (400, "reasoning_format"))

    def test_template_kwargs_defaults(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        srv.template = self.mk.make_template(THINK.replace("{% endfor %}", "{% endfor %}[{{ reasoning_effort }}]"))
        prompt = lambda body: json.loads(_post(http_.port, "/apply-template", {"messages": [{"role": "user", "content": "q"}],
                                                                               **body})[1])["prompt"]
        self.assertTrue(prompt({}).endswith("[]<|im_start|>assistant\n"))
        srv.args.chat_template_kwargs = {"enable_thinking": True, "reasoning_effort": "low"}
        self.assertTrue(prompt({}).endswith("[low]<|im_start|>assistant\n<think>\n"))
        self.assertTrue(prompt({"chat_template_kwargs": {"enable_thinking": False}}).endswith("[low]<|im_start|>assistant\n"))
        self.assertTrue(prompt({"reasoning_effort": "high"}).endswith("[high]<|im_start|>assistant\n<think>\n"))
        self.assertTrue(prompt({"reasoning_effort": "none"}).endswith("[low]<|im_start|>assistant\n"))
        status, data = _post(http_.port, "/apply-template", {"messages": [], "chat_template_kwargs": "x"})
        self.assertEqual(status, 400, data)

    def test_options(self) -> None:
        import contextlib
        import io
        from unittest import mock
        for argv in (["--reasoning-format", "raw"], ["--chat-template-kwargs", "{"], ["--chat-template-kwargs", "[1]"],
                     ["--chat-template-kwargs", '{"add_vision_id": true}']):
            err = io.StringIO()
            with mock.patch.object(self.mk.sys, "argv", ["mk_server.py", "-m", "x.gguf", *argv]), \
                    contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                self.mk.main()
            self.assertEqual(cm.exception.code, 2, argv)
            self.assertIn(argv[0], err.getvalue())


class _ProgressEngine(_ScriptEngine):
    """a prefill of n_chunks chunks of chunk_s seconds that reports its progress as mk_prefill_progress does"""

    def __init__(self, pieces, n_chunks=6, chunk_s=0.25, **kw):
        super().__init__(pieces, **kw)
        self.n_chunks, self.chunk_s, self.prog = n_chunks, chunk_s, (0, 0)

    def prefill_progress(self):
        return self.prog

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        for c in range(self.n_chunks):
            time.sleep(self.chunk_s)
            self.prog = (len(toks) * (c + 1) // self.n_chunks, len(toks))
        return super().prefill(toks, ck_at, cks, images)


class RequestFieldTests(_HttpCase):
    """llama-server's return_progress, timings_per_token and t_max_predict_ms; its other fields accepted when
    harmless, a 400 when they would change the output"""

    def _stream(self, http_, body):
        _, events = _sse(http_.raw(_request({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 20,
                                             "stream": True, **body}), until=b"0\r\n\r\n", timeout=10))
        self.assertEqual(events[-1], b"[DONE]")
        return [json.loads(e) for e in events[:-1]]

    def test_return_progress(self) -> None:
        srv, http_ = self.serve(_ProgressEngine(["a", "b", "c"]))
        evs = self._stream(http_, {"return_progress": True})
        prog = [e["prompt_progress"] for e in evs if "prompt_progress" in e]
        self.assertGreaterEqual(len(prog), 3)  # (start, at least one while it runs, end)
        total = prog[0]["total"]
        self.assertEqual((prog[0]["cache"], prog[0]["processed"], prog[-1]["processed"]), (0, 0, total))
        self.assertEqual([p["processed"] for p in prog], sorted(p["processed"] for p in prog))
        self.assertTrue(all(set(p) == {"total", "cache", "processed", "time_ms"} for p in prog))
        self.assertTrue(all(e["choices"][0]["delta"] == {"role": "assistant", "content": None} for e in evs if "prompt_progress" in e))
        last = max(i for i, e in enumerate(evs) if "prompt_progress" in e)
        self.assertEqual("".join(c["delta"].get("content") or "" for e in evs[last:] for c in e["choices"]), "abc")
        # a follow-up that reuses the cached prompt reports it as cache
        prog = [e["prompt_progress"] for e in self._stream(http_, {"return_progress": True, "messages": [
            {"role": "user", "content": "hello"}, {"role": "assistant", "content": "abc"}, {"role": "user", "content": "more"}]})
            if "prompt_progress" in e]
        self.assertGreater(prog[0]["cache"], 0)
        self.assertEqual(prog[0]["processed"], prog[0]["cache"])
        self.assertIsNone(srv.on_progress)
        self.assertFalse(any("prompt_progress" in e for e in self._stream(http_, {})))  # (only when asked)

    def test_timings_per_token(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["a", "b", "c", "d"]))
        evs = [e for e in self._stream(http_, {"timings_per_token": True}) if e["choices"] and e["choices"][0]["delta"].get("content")]
        n = [e["timings"]["predicted_n"] for e in evs]
        self.assertEqual(n, sorted(n))
        self.assertEqual(len(n), 4)
        self.assertTrue(all({"prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second"} <= set(e["timings"])
                            for e in evs))
        self.assertFalse(any("timings" in e for e in self._stream(http_, {}) if e["choices"] and e["choices"][0]["delta"].get("content")))

    def test_t_max_predict_ms(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["line\n"] * 200, delay=0.02))
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 150}
        status, data = http_.post({**body, "t_max_predict_ms": 100})
        o = json.loads(data)
        self.assertEqual((status, o["choices"][0]["finish_reason"]), (200, "length"))
        self.assertLess(o["usage"]["completion_tokens"], 60)  # (~2 tokens per 20 ms cycle)
        self.assertTrue(o["choices"][0]["message"]["content"].endswith("line"))  # (ended on a newline token)
        o = json.loads(http_.post({**body, "t_max_predict_ms": 0})[1])
        self.assertEqual(o["usage"]["completion_tokens"], 150)
        _, http_ = self.serve(_ScriptEngine(["word "] * 100, delay=0.02))  # (no newline: no stop, as llama-server)
        o = json.loads(http_.post({**body, "max_tokens": 60, "t_max_predict_ms": 50})[1])
        self.assertEqual(o["usage"]["completion_tokens"], 60)

    def test_other_fields(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        base = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4}
        for extra in ({"n_keep": 10, "n_discard": 0, "cache_prompt": False, "id_slot": 0, "response_fields": ["content"],
                       "return_tokens": True, "n_cache_reuse": 256, "sse_ping_interval": 30, "verbose": True},
                      {"id_slot": -1, "n_cmpl": 1, "n_indent": 0, "t_max_predict_ms": -1},
                      {"samplers": "edkypmxt"}, {"samplers": "kpmt"}, {"samplers": ["top_k", "top-p", "minp", "temp"]},
                      {"samplers": ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"]},
                      {"samplers": "ekpmt", "presence_penalty": 0.5}, {"samplers": ["top_k", "unknown", "top_p", "min_p", "temperature"]}):
            status, data = http_.post({**base, **extra})
            self.assertEqual(status, 200, (extra, data))
        for extra, field in (({"id_slot": 1}, "id_slot"), ({"n_cmpl": 2}, "n_cmpl"), ({"n_indent": 4}, "n_indent"),
                             ({"t_max_predict_ms": "soon"}, "t_max_predict_ms"), ({"samplers": "tkpm"}, "samplers"),
                             ({"samplers": "kpm"}, "samplers"), ({"samplers": "kpmt", "frequency_penalty": 1}, "samplers"),
                             ({"samplers": ["top_k", "adaptive_p", "top_p", "min_p", "temperature"]}, "samplers"),
                             ({"samplers": "kkpmt"}, "samplers"), ({"samplers": 3}, "samplers")):
            status, data = http_.post({**base, **extra})
            self.assertEqual((status, json.loads(data)["error"]["message"].split(":")[0]), (400, field), extra)


class StreamOpeningTests(_HttpCase):
    """streamed chat completions and messages open (status 200, headers, the first event) when the image encodes or
    the prefill start, not at the first token, and send a keep-alive every RESP_KEEPALIVE_S while the prompt is
    processed: an SSE comment on chat, Anthropic's ping on /v1/messages (after message_start); the rest of the stream is
    a stream's without them; a failure after the opening is an event of the stream, a refusal before it a status"""

    HI = [{"role": "user", "content": "hello"}]
    # (route, request, the first content event's bytes)
    ROUTES = (("/v1/chat/completions", {"messages": HI, "max_tokens": 20, "stream": True}, b'"content": "a'),
              ("/v1/messages", {"messages": HI, "max_tokens": 20, "stream": True}, b"event: content_block_start"))

    def timed(self, http_, path, body, first):
        """(seconds to the response's head, seconds to the first content event, the raw response)"""
        data = json.dumps(body).encode()
        req = (b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
               b"Connection: close\r\n\r\n%s")
        out, t_head, t_first, t0 = b"", None, None, time.monotonic()
        with socket.create_connection(("127.0.0.1", http_.port), timeout=20) as s:
            s.sendall(req % (path.encode(), len(data), data))
            while True:
                b = s.recv(65536)
                if not b:
                    break
                out += b
                if t_head is None and b"\r\n\r\n" in out:
                    t_head = time.monotonic() - t0
                if t_first is None and first in out:
                    t_first = time.monotonic() - t0
        return t_head, t_first, out

    def events(self, path, raw):
        """the stream's events without the ids and times that differ between runs, its keep-alives left out (chat:
        comments, which _sse drops; messages: the pings after message_start's own)"""
        if path == "/v1/chat/completions":
            return [{k: v for k, v in json.loads(e).items() if k not in ("id", "created", "timings")}
                    for e in _sse(raw)[1][:-1]]
        evs = _sse_events(raw)[1]
        evs[0][1]["message"]["id"] = ""
        return evs[:2] + [e for e in evs[2:] if e[0] != "ping"]

    def test_a_stream_opens_when_the_prefill_starts_and_keeps_alive(self) -> None:
        for path, body, first in self.ROUTES:
            _, http_ = self.serve(_ScriptEngine(["a", "b", "c"]))
            want = self.events(path, self.timed(http_, path, body, first)[2])  # (an instant prefill: no keep-alives)
            _, http_ = self.serve(_ProgressEngine(["a", "b", "c"], n_chunks=6, chunk_s=0.25))  # (1.5 s of prefill)
            with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.3):
                t_head, t_first, raw = self.timed(http_, path, body, first)
            self.assertLess(t_head, 0.75, path)  # (at the prefill's start, its 1.5 s still to come)
            self.assertGreater(t_first, 1.4, path)
            before = raw[:raw.rindex(b"data: ", 0, raw.index(first))]  # (to the first content event)
            if path == "/v1/chat/completions":
                self.assertGreaterEqual(before.count(b"\r\n: keep-alive\n\n\r\n"), 2, before)  # (~0.5, ~1.0, ~1.5 s)
                self.assertEqual(before.count(b"data: "), 1, before)  # (the role chunk, then comments only)
            else:
                names = [n for n, _ in _sse_events(raw)[1]]
                names = names[:names.index("content_block_start")]
                self.assertEqual(names[0], "message_start")
                self.assertGreaterEqual(len(names), 4, names)  # (its ping, then at ~0.5, ~1.0, ~1.5 s)
                self.assertEqual(set(names[1:]), {"ping"})
            self.assertEqual(self.events(path, raw), want, path)  # (message_start's usage too)

    def test_a_stream_opens_when_its_images_start_encoding(self) -> None:
        class SlowEncode(_FakeVisionLib):  # (1.2 s of CPU encoding before the prefill; the prefill itself is instant)
            def mkv_image_encode(self, ctx, h):
                time.sleep(1.2)
                return super().mkv_image_encode(ctx, h)
        png = base64.b64encode(b"png").decode()
        parts = {"/v1/chat/completions": {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
                 "/v1/messages": {"type": "image",
                                  "source": {"type": "base64", "media_type": "image/png", "data": png}}}
        for path, body, first in self.ROUTES:
            srv, http_ = self.serve(_ScriptEngine(["a", "b", "c"]))
            v = object.__new__(self.mk.Vision)
            v.L, v.ctx, v.cache, v.cache_max = SlowEncode(), 1, {}, 8
            srv.vision, srv.vis_start, srv.vis_end, srv.img_pad = v, 1001, 1002, 1003
            body = {**body, "messages": [{"role": "user", "content": [{"type": "text", "text": "what?"}, parts[path]]}]}
            with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.3):
                t_head, t_first, raw = self.timed(http_, path, body, first)
            self.assertLess(t_head, 0.6, path)
            self.assertGreater(t_first, 1.1, path)
            before = raw[:raw.index(first)]
            if path == "/v1/chat/completions":
                self.assertGreaterEqual(before.count(b": keep-alive\n\n"), 2, before)  # (~0.5, ~1.0 s)
            else:
                evs = _sse_events(raw)[1]
                self.assertGreaterEqual([n for n, _ in evs].count("ping"), 3)  # (its own, then ~0.5, ~1.0 s)
                start, delta = evs[0][1]["message"]["usage"], evs[-2][1]["usage"]  # (message_start's, message_delta's)
                self.assertEqual((evs[0][0], evs[-2][0]), ("message_start", "message_delta"))
                self.assertEqual((start["input_tokens"], start["cache_read_input_tokens"]),
                                 (delta["input_tokens"], delta["cache_read_input_tokens"]))
                self.assertGreater(start["input_tokens"], 6)  # (the image's rows are in it)

    def test_a_failure_after_the_opening_is_an_event_and_a_refusal_before_it_a_status(self) -> None:
        class FailingPrefill(_ProgressEngine):
            def prefill(self, toks, ck_at=-1, cks=(), images=()):
                time.sleep(0.3)
                raise RuntimeError("prefill: out of memory (test)")
        for path, body, first in self.ROUTES:
            srv, http_ = self.serve(FailingPrefill(["a"]))
            err = io.StringIO()
            with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
                _, _, raw = self.timed(http_, path, body, first)
            self.assertTrue(raw.startswith(b"HTTP/1.1 200 "), raw[:200])
            self.assertIn("out of memory (test)", err.getvalue())
            if path == "/v1/chat/completions":
                payloads = _sse(raw)[1]
                self.assertEqual(payloads[-1], b"[DONE]")
                e = json.loads(payloads[-2])["error"]
                self.assertEqual((e["type"], e["code"], e["message"]),
                                 ("server_error", 500, "prefill: out of memory (test)"))
            else:
                evs = _sse_events(raw)[1]
                self.assertEqual([n for n, _ in evs][:2] + [evs[-1][0]], ["message_start", "ping", "error"])
                self.assertEqual(evs[-1][1]["error"], {"type": "api_error", "message": "prefill: out of memory (test)"})
            # (refused before the opening: a prompt over the context, a bad parameter)
            srv.args.ctx = 8
            for bad in ({"messages": [{"role": "user", "content": "x" * 50}]}, {"temperature": "hot"}):
                st, _, raw = self.timed(http_, path, {**body, **bad}, first)
                self.assertTrue(raw.startswith(b"HTTP/1.1 400 "), (path, bad, raw[:200]))
                self.assertNotIn(b"text/event-stream", raw)


class HeldTextKeepAliveTests(_HttpCase):
    """while the decode loop holds text back (a call to a function that was not offered, a value that goes out whole at its
    end), each stream gets the keep-alive it gets during a prefill; one that sends gets none, and none follows its end"""

    USER = [{"role": "user", "content": "go"}]
    PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")

    def body(self, path, custom=False):
        fn = WRITE[0]["function"]
        if path == "/v1/responses":
            tool = {"type": "custom", "name": "write"} if custom else {"type": "function", **fn}
            return {"input": "go", "tools": [tool], "stream": True}
        tools = WRITE if path == "/v1/chat/completions" else [{"name": "write", "input_schema": fn["parameters"]}]
        return {"messages": self.USER, "max_tokens": 900, "tools": tools, "stream": True}

    def frames(self, http_, path, **kw):
        """the stream's pieces, each one HTTP chunk: whole events or comments"""
        data = json.dumps(self.body(path, **kw)).encode()
        raw = http_.raw(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                        % (path.encode(), len(data), data), until=b"\r\n0\r\n\r\n", timeout=10)
        body, out, pos = raw.partition(b"\r\n\r\n")[2], [], 0
        while True:
            eol = body.index(b"\r\n", pos)
            n = int(body[pos:eol], 16)
            if n == 0:
                self.assertEqual(body[pos:], b"0\r\n\r\n", path)  # (nothing after the end)
                return out
            out.append(body[eol + 2:eol + 2 + n].decode())
            self.assertTrue(out[-1].endswith("\n\n"), out[-1])
            pos = eol + 4 + n

    @staticmethod
    def alive(path, frame):
        return frame.startswith({"/v1/chat/completions": ": keep-alive\n\n", "/v1/messages": "event: ping\n",
                                 "/v1/responses": "event: response.in_progress\n"}[path])

    def plain(self, path, frames):
        """the events that are no keep-alives, without what differs between two runs (ids, times, sequence numbers)"""
        ids, out = {}, []

        def norm(v, key=""):
            if isinstance(v, dict):
                return {k: norm(x, k) for k, x in v.items() if k not in (
                    "created", "created_at", "completed_at", "timings", "sequence_number")}
            if isinstance(v, list):
                return [norm(x) for x in v]
            return ids.setdefault(v, len(ids)) if key in ("id", "item_id", "call_id") and v else v
        for f in frames:
            if not self.alive(path, f):
                data = f.partition("data: ")[2].strip()
                out.append(norm(json.loads(data)) if data != "[DONE]" else data)
        return out

    def test_a_stream_whose_text_is_held_back_keeps_alive(self) -> None:
        held = {"a call to a function not offered": _call("other", content="v" * 120),
                "the next in its tag": _row(_call("write", path="p"), _call("other", content="v" * 120)),
                "a value sent whole": _call("write", opts={"a": "v" * 120}), "a custom tool's input": _call("write", input="v" * 120)}
        for what, call in held.items():
            for path in self.PATHS if "custom" not in what else self.PATHS[2:]:
                kw = {"custom": True} if "custom" in what else {}
                pieces = ["I ", "look.\n\n"] + _pieces(call)
                want = self.frames(self.serve(_ScriptEngine(pieces))[1], path, **kw)
                opening = sum(self.alive(path, f) for f in want)  # (message_start's ping, response.created's in_progress)
                self.assertEqual(opening, path != "/v1/chat/completions", (what, path))
                _, http_ = self.serve(_ScriptEngine(pieces, delay=0.03))  # (~50 tokens, two a cycle: ~0.7 s held)
                t0 = time.monotonic()
                with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.15):
                    got = self.frames(http_, path, **kw)
                took = time.monotonic() - t0
                self.assertEqual(self.plain(path, got), self.plain(path, want), (what, path))
                at = [i for i, f in enumerate(got) if self.alive(path, f)][opening:]
                self.assertGreaterEqual(len(at), 2, (what, path, got))
                self.assertLessEqual(len(at), took / 0.15, (what, path, got))  # (one per interval, not one per cycle)
                self.assertTrue(any('"I' in f for f in got[:at[0]]), (what, path, got))  # (behind the text before the call)
                self.assertLess(at[-1], len(got) - 1, (what, path))
                if path == "/v1/responses":
                    evs = [json.loads(f.partition("data: ")[2]) for f in got]
                    self.assertEqual([e["sequence_number"] for e in evs], list(range(len(evs))))
                    self.assertEqual({evs[i]["response"]["status"] for i in at}, {"in_progress"})
                    self.assertTrue(all(evs[i]["response"]["output"] for i in at))  # (the message before the call)

    def test_a_stream_that_sends_gets_none(self) -> None:
        pieces = _pieces("Some text goes out in every cycle. " * 3 + "\n\n" + _call("write", content="v" * 120))
        for path in self.PATHS:
            _, http_ = self.serve(_ScriptEngine(pieces, delay=0.02))  # (~1 s)
            with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.5):
                got = self.frames(http_, path)
            self.assertEqual(sum(self.alive(path, f) for f in got), path != "/v1/chat/completions", (path, got))

    def test_a_client_that_left_while_text_was_held_back_stops_the_generation(self) -> None:
        for path in self.PATHS:
            eng = _ScriptEngine(["I look.\n", "<tool_call>\n<function=other>\n<parameter=content>\n"], eog=False, delay=0.01)
            srv, http_ = self.serve(eng)
            data, lines = json.dumps(self.body(path)).encode(), []
            with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.02), \
                    mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
                with socket.create_connection(("127.0.0.1", http_.port)) as s:
                    s.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), len(data), data))
                    end = time.monotonic() + 5
                    while eng.cycles < 10 and time.monotonic() < end:
                        time.sleep(0.01)
                with srv.lock.turn(lambda: False):  # (free once the request has ended)
                    c = eng.cycles
                self.assertLess(c, 200, path)
                self.assertEqual(["the client disconnected after" in ln for ln in lines], [True], (path, lines))


class ChunkedBodyTests(_HttpCase):
    """Transfer-Encoding: chunked request bodies (Node fetch with a stream body, Go, proxies), decoded into a buffer
    capped at MK_MAX_BODY_MB; malformed framing is a 400 and the connection closes"""

    HEAD = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
    BODY = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()

    def _status(self, raw):
        line = raw.split(b"\r\n", 1)[0]
        return int(line.split()[1]) if line.startswith(b"HTTP/1.1 ") else None

    @staticmethod
    def chunks(data, sizes, ext=b"", upper=False, trailers=b""):
        out, i = b"", 0
        for n in sizes:
            part, i = data[i:i + n], i + n
            out += (b"%X" if upper else b"%x") % len(part) + ext + b"\r\n" + part + b"\r\n"
        return out + b"0" + ext + b"\r\n" + trailers + b"\r\n"

    def test_valid_bodies(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        b = self.BODY
        for enc in (self.chunks(b, [len(b)]), self.chunks(b, [1] * len(b)), self.chunks(b, [7, 13, 1000], upper=True),
                    self.chunks(b, [10, 1000], ext=b" ;name=value", trailers=b"X-Checksum: abc\r\nX-More: 1\r\n")):
            for te in (b"chunked", b"Chunked", b" chunked "):
                raw = http_.raw(self.HEAD + b"Transfer-Encoding: " + te + b"\r\n\r\n" + enc, until=b"}")
                self.assertEqual(self._status(raw), 200, (enc[:60], raw[:300]))
                self.assertIn(b'"content": "ok"', raw)
        # keep-alive: the next request on the connection after a chunked one (body and trailers fully read)
        req = self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + self.chunks(b, [5, 1000], trailers=b"T: 1\r\n")
        raw = http_.raw(req + req, until=b"}")
        if raw.count(b"HTTP/1.1 200") < 2:
            with socket.create_connection(("127.0.0.1", http_.port), timeout=5) as s:
                s.sendall(req + req)
                raw, t0 = b"", time.time()
                while raw.count(b'"content": "ok"') < 2 and time.time() - t0 < 5:
                    raw += s.recv(65536)
        self.assertEqual(raw.count(b"HTTP/1.1 200"), 2, raw[:600])
        # Expect: 100-continue, then the chunks
        with socket.create_connection(("127.0.0.1", http_.port), timeout=5) as s:
            s.sendall(self.HEAD + b"Transfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n")
            self.assertTrue(s.recv(100).startswith(b"HTTP/1.1 100"))
            s.sendall(self.chunks(b, [20, 1000]))
            raw, t0 = b"", time.time()
            while b'"content": "ok"' not in raw and time.time() - t0 < 5:
                raw += s.recv(65536)
            self.assertEqual(self._status(raw), 200, raw[:300])

    def test_malformed_framing(self) -> None:
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        b = self.BODY
        good = self.chunks(b, [len(b)])
        cases = [(b"zz\r\n" + b + b"\r\n0\r\n\r\n", 400, b"bad chunk size"),  # (not hex)
                 (b"\r\n" + b, 400, b"bad chunk size"),  # (empty size)
                 (b"%x\r\n%sXY0\r\n\r\n" % (len(b), b), 400, b"without its CRLF"),  # (no CRLF after the data)
                 (b"0" * 17 + b"1\r\n", 400, b"bad chunk size"),  # (over 16 hex digits)
                 (b"1" * 5000, 400, b"chunk-size line"),  # (a size line that never ends)
                 (b"-5\r\n", 400, b"bad chunk size"),
                 (b"%x\n%s\r\n0\r\n\r\n" % (len(b), b), 400, b"chunk-size line"),  # (LF only)
                 (b"%x\r\n%s\r\n0\r\n" % (len(b), b) + b"X: y\r\n" * 70 + b"\r\n", 400, b"trailer lines"),
                 (b"%x\r\n%s\r\n0\r\n" % (len(b), b) + b"X: y\r\n" * 65 + b"\r\n", 400, b"trailer lines"),  # (64 at most)
                 (b"%x\r\n%s\r\n0\r\nX: " % (len(b), b) + b"y" * 5000, 400, b"trailer line")]
        for enc, code, words in cases:
            raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + enc)
            self.assertEqual(self._status(raw), code, (enc[:40], raw[:300]))
            self.assertIn(words, raw)
            self.assertIn(b"Connection: close", raw)
        for head, code in ((b"Transfer-Encoding: gzip, chunked\r\n", 501), (b"Transfer-Encoding: deflate\r\n", 501),
                           (b"Transfer-Encoding: chunked, chunked\r\n", 501),  # (chunked twice: two framings)
                           (b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n", 501),
                           (b"Transfer-Encoding: chunked\r\nContent-Length: %d\r\n" % len(good), 400)):
            raw = http_.raw(self.HEAD + head + b"\r\n" + good)
            self.assertEqual(self._status(raw), code, (head, raw[:300]))
        raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + good[:-2] + b"X: y\r\n" * 64 + b"\r\n",
                        until=b"}", timeout=10)
        self.assertEqual(self._status(raw), 200, raw[:300])  # (64 trailer lines are read and dropped)
        self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0], 200)

    def test_the_body_limit(self) -> None:
        from unittest import mock
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1):
            t = time.time()
            raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n%x\r\n" % ((1 << 20) + 1))  # (refused unread)
            self.assertEqual((self._status(raw), b"MK_MAX_BODY_MB" in raw), (413, True), raw[:300])
            self.assertLess(time.time() - t, 2.0)
            # over the limit across chunks: refused when the chunk that passes it is announced
            piece = b"x" * 300000
            raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + (b"%x\r\n%s\r\n" % (len(piece), piece)) * 4)
            self.assertEqual(self._status(raw), 413, raw[:300])
            big = json.dumps({"messages": [{"role": "user", "content": "x" * 900000}], "max_tokens": 2}).encode()
            raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + self.chunks(big, [65536] * 16), until=b"}",
                            timeout=20)
            self.assertNotEqual(self._status(raw), 413, raw[:300])  # (under the limit: read whole)

    def test_the_chunk_limit(self) -> None:
        """a chunk costs the same whatever it holds: at most one for every 64 bytes of MK_MAX_BODY_MB"""
        _, http_ = self.serve(_ScriptEngine(["ok"]))
        most = (1 << 20) // 64
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}).encode()
        with mock.patch.object(self.mk, "MAX_BODY_MB", 1):
            for n, code in ((most, 200), (most + 1, 413)):  # (one-byte chunks: JSON and blanks after it)
                raw = http_.raw(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n" + self.chunks(body.ljust(n), [1] * n),
                                until=b"}", timeout=20)
                self.assertEqual(self._status(raw), code, (n, raw[:300]))
            self.assertIn(b"in more than 16,384 chunks", raw)
            self.assertIn(b"Connection: close", raw)

    def test_a_client_that_leaves_mid_body(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(["ok"]))
        with socket.create_connection(("127.0.0.1", http_.port), timeout=5) as s:
            s.sendall(self.HEAD + b"Transfer-Encoding: chunked\r\n\r\n100\r\nabc")
        time.sleep(0.2)
        self.assertEqual(http_.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0], 200)


class SdkStreamTests(_HttpCase):
    """the official SDKs' stream accumulators rebuild the streamed calls (skipped when the SDK is not installed)"""

    TEXT = "Writing.\n\n" + _call("write", path="/tmp/a", content="x \"y\"\n" * 8, mode=7) + "\n" + _call("write", path="/b")

    def test_openai_sdk(self) -> None:
        try:
            import openai
        except ImportError:
            self.skipTest("openai is not installed")
        _, http_ = self.serve(_ScriptEngine(_pieces(self.TEXT)))
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{http_.port}/v1", api_key="x", max_retries=0)
        self.addCleanup(client.close)
        kw = dict(model="m", messages=[{"role": "user", "content": "go"}], tools=WRITE)
        whole = client.chat.completions.create(**kw)
        stream = getattr(client.chat.completions, "stream", None) or client.beta.chat.completions.stream
        with stream(**kw) as s:
            final = s.get_final_completion()
        a, b = whole.choices[0], final.choices[0]
        self.assertEqual((b.finish_reason, b.message.content), (a.finish_reason, a.message.content))
        self.assertEqual([(t.function.name, t.function.arguments) for t in b.message.tool_calls],
                         [(t.function.name, t.function.arguments) for t in a.message.tool_calls])
        self.assertEqual(json.loads(b.message.tool_calls[0].function.arguments)["mode"], 7)

    def test_anthropic_sdk(self) -> None:
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic is not installed")
        _, http_ = self.serve(_ScriptEngine(_pieces(self.TEXT)))
        client = anthropic.Anthropic(base_url=f"http://127.0.0.1:{http_.port}", api_key="x", max_retries=0)
        self.addCleanup(client.close)
        kw = dict(model="m", max_tokens=500, messages=[{"role": "user", "content": "go"}],
                  tools=[{"name": "write", "input_schema": WRITE[0]["function"]["parameters"]}])
        whole = client.messages.create(**kw)
        with client.messages.stream(**kw) as s:
            final = s.get_final_message()
        self.assertEqual(final.stop_reason, whole.stop_reason)
        self.assertEqual([b.type for b in final.content], [b.type for b in whole.content])
        self.assertEqual([b.input for b in final.content if b.type == "tool_use"],
                         [b.input for b in whole.content if b.type == "tool_use"])

    def test_anthropic_sdk_threads_and_tool_runner_keep_the_conversation(self) -> None:
        # (both send a thread's new messages only, until the server says it has none)
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic is not installed")
        for tool_run in (False, True):
            srv, http_ = self.serve(_ScriptEngine(_pieces(_call("add", a=2) if tool_run else "Fine.")))
            seen, render = [], srv.render
            srv.render = lambda body: (seen.append([m["role"] for m in body["messages"]]), render(body))[1]  # noqa: B023
            client = anthropic.Anthropic(base_url=f"http://127.0.0.1:{http_.port}", api_key="x", max_retries=0)
            self.addCleanup(client.close)
            if tool_run:
                def add(a: int) -> str:
                    """adds one"""
                    return str(a + 1)
                turns = list(client.beta.messages.tool_runner(
                    model="m", max_tokens=200, tools=[anthropic.beta_tool(add)], max_iterations=3,
                    messages=[{"role": "user", "content": "go"}]))
                self.assertEqual([t.stop_reason for t in turns], ["tool_use"] * 3)
                self.assertEqual(seen[-1], ["user", "assistant", "tool", "assistant", "tool"])
            else:
                thread = client.beta.messages.thread(model="m", max_tokens=50, system="Be brief.")
                for text in ("one", "two", "three"):
                    reply = thread.send({"role": "user", "content": text})
                self.assertEqual(reply.content[0].text, "Fine.")
                self.assertEqual(seen[-1], ["system"] + ["user", "assistant"] * 2 + ["user"])

    def test_thinking_streams_accumulate_to_the_whole_reply(self) -> None:
        # (Qwen3.8's template opens the thinking block: the SDKs rebuild reasoning, text and call from each route's stream
        # as the non-streamed reply has them)
        try:
            import anthropic
            import openai
        except ImportError:
            self.skipTest("openai / anthropic is not installed")
        text = "Let me think.\n\nOK.\n</think>\n\nWriting now.\n\n" + _call("write", path="/tmp/a", content="x\n", mode=7)
        srv, http_ = self.serve(_ScriptEngine(_pieces(text)))
        srv.template = self.mk.make_template((ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(
            encoding="utf-8"))
        base = f"http://127.0.0.1:{http_.port}"
        a = anthropic.Anthropic(base_url=base, api_key="x", max_retries=0)
        o = openai.OpenAI(base_url=base + "/v1", api_key="x", max_retries=0)
        self.addCleanup(a.close)
        self.addCleanup(o.close)
        kw = dict(model="m", max_tokens=500, messages=[{"role": "user", "content": "go"}], thinking={
            "type": "enabled", "budget_tokens": 1024}, tools=[{"name": "write", "input_schema": WRITE[0]["function"]["parameters"]}])
        whole = a.messages.create(**kw)
        with a.messages.stream(**kw) as s:
            final = s.get_final_message()
        blocks = lambda m: [(b.type, getattr(b, "thinking", None), getattr(b, "text", None), getattr(b, "input", None))  # noqa: E731
                            for b in m.content]
        self.assertEqual((blocks(final), final.stop_reason), (blocks(whole), whole.stop_reason))
        self.assertEqual([b[0] for b in blocks(whole)], ["thinking", "text", "tool_use"])
        rk = dict(model="m", input="go", tools=[{"type": "function", "name": "write", "parameters": WRITE[0]["function"][
            "parameters"]}], include=["reasoning.encrypted_content"])
        rw = o.responses.create(**rk)
        with o.responses.stream(**rk) as s:
            rf = s.get_final_response()
        items = lambda r: [(i.type, getattr(i, "content", None) and [getattr(c, "text", None) for c in i.content],  # noqa: E731
                            getattr(i, "arguments", None), getattr(i, "status", None)) for i in r.output]
        self.assertEqual((items(rf), rf.status, rf.usage.output_tokens_details.reasoning_tokens),
                         (items(rw), rw.status, rw.usage.output_tokens_details.reasoning_tokens))
        self.assertEqual([i[0] for i in items(rw)], ["reasoning", "message", "function_call"])
        ck = dict(model="m", messages=[{"role": "user", "content": "go"}], tools=WRITE)
        cw = o.chat.completions.create(**ck)
        stream = getattr(o.chat.completions, "stream", None) or o.beta.chat.completions.stream
        with stream(**ck) as s:
            cf = s.get_final_completion()
        def msg(c):
            m = c.choices[0].message
            return ((m.model_extra or {}).get("reasoning_content"), m.content,
                    [(t.function.name, t.function.arguments) for t in m.tool_calls])
        self.assertEqual(msg(cf)[1:], msg(cw)[1:])
        self.assertEqual(msg(cw)[0].strip(), "Let me think.\n\nOK.")
        self.assertEqual(msg(cf)[0].strip(), msg(cw)[0].strip())  # (a chat stream's reasoning keeps its trailing newline)


class TemplateStartupCheckTests(_HttpCase):
    """the chat template is rendered once at startup with the configured kwargs (llama-server renders it at startup
    too): one that fails on a short conversation is a console warning before the first request's 400"""

    def test_a_template_that_fails_is_a_warning_at_startup(self) -> None:
        from test_mk_server import _GgufEngine
        original, unsloth = ((ROOT / "tests" / "templates" / f"qwen38_{n}.jinja").read_text(encoding="utf-8")
                             for n in ("original", "unsloth"))
        dated = "{{ strftime_now('%Y') }}{% for m in messages %}{{ m.content }}{% endfor %}"  # (llama.cpp's function)
        cases = ((unsloth, None, None), (original, None, None), (unsloth, {"reasoning_effort": "high"}, None),
                 (original, {"reasoning_effort": "high"}, "with --chat-template-kwargs: TemplateError: Unexpected "
                                                          "reasoning effort high"),
                 (original, {"reasoning_effort": "xhigh", "other": 1}, None), (dated, None, "UndefinedError"))
        for tmpl, kw, want in cases:
            args = types.SimpleNamespace(lib="libqwen38mk.so", model="test.gguf", ctx=4096, draft=4, draft_vocab=None,
                                         kv="q8", no_mtp=False, mtp=None, mmproj=None, ck_every=0, ck_msgs=0,
                                         chat_template_src=None, chat_template_kwargs=kw)
            lines = []
            with mock.patch.object(self.mk, "Engine", lambda *a: _GgufEngine(tmpl)), \
                    mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
                self.mk.Server(args)
            warned = [ln for ln in lines if "chat template fails" in ln]
            self.assertEqual(len(warned), 1 if want else 0, (kw, lines))
            if want:
                self.assertIn(want, warned[0])


class StartupBranchTests(_HttpCase):
    """Server's startup branches that need no engine: SlotServer drops --mmproj (--agents serves text only), and
    setup_video's answer for each missing piece"""

    def test_agents_drop_mmproj(self) -> None:
        args, lines = types.SimpleNamespace(mmproj="mm.gguf"), []
        with mock.patch.object(self.mk.Server, "__init__", lambda self, a: None), \
                mock.patch.object(self.mk, "log", lambda *a: lines.append(" ".join(map(str, a)))):
            self.mk.SlotServer(args)
        self.assertIsNone(args.mmproj)
        self.assertEqual([ln for ln in lines if "--mmproj ignored" in ln], [
            "--mmproj ignored: --agents serves text only (images and video need the server without --agents)"])

    def test_setup_video(self) -> None:
        mk = self.mk

        class Decoder:
            version = "ffmpeg version 7.1 Copyright"
            fail = None

            def __init__(self, exe, codecs=None):
                self.exe, self.codecs = exe, codecs

            def check(self):
                if Decoder.fail:
                    raise RuntimeError(Decoder.fail)

        def run(frames_ok=True, backend="vit_cpu", exe="/usr/bin/ffmpeg", fail=None, **kw):
            srv = object.__new__(mk.Server)
            srv.vision = types.SimpleNamespace(frames_ok=frames_ok, backend=backend)
            args = types.SimpleNamespace(**{"video_max_tokens": 0, "vision_lib": "libqwen38vision.so", "ffmpeg": None,
                                            "video_fps": 2.0, "image_max_tokens": 0, **kw})
            lines, Decoder.fail = [], fail
            with mock.patch.object(mk, "find_ffmpeg", lambda _: exe), mock.patch.object(mk, "VideoDecoder", Decoder), \
                    mock.patch.object(mk, "log", lambda *a: lines.append(" ".join(map(str, a)))), \
                    mock.patch.dict(os.environ, {"MK_FFMPEG": ""}):
                srv.setup_video(args)
            self.assertEqual(getattr(srv.vision, "webp_exe", None), exe if srv.video_ok and mk.mk_limits.IMAGE_WEBP else None)
            return srv.video_ok, srv.decoder, lines
        ok, dec, lines = run()
        self.assertEqual((ok, dec.exe, lines), (True, "/usr/bin/ffmpeg", []))
        self.assertEqual(run(video_codecs="h264,prores")[1].codecs, "h264,prores")  # (--video-codecs)
        with mock.patch.object(mk.mk_limits, "IMAGE_WEBP", 0):  # (MK_IMAGE_WEBP=0: videos only)
            run()
        self.assertEqual(run(frames_ok=False)[::2], (False, ["video input off: libqwen38vision.so has no video frames "
                                                             "(mkv_frames_load): rebuild it"]))
        self.assertEqual(run(exe=None)[::2], (False, ["video input off: no ffmpeg (--ffmpeg / MK_FFMPEG, ffmpeg on PATH, or "
                                                      "pip install imageio-ffmpeg)"]))
        self.assertEqual(run(exe=None, ffmpeg="/opt/ff")[::2], (False, ["video input off: ffmpeg not found at /opt/ff"]))
        self.assertEqual(run(fail="ffmpeg -version failed")[::2], (False, ["video input off: ffmpeg -version failed"]))
        with self.assertRaisesRegex(RuntimeError, "needs the cpu vision backend"):
            run(backend="libmtmd", video_max_tokens=256)


class LiteralPutBackTests(unittest.TestCase):
    """LiteralTemplate's check puts the request's special-token texts back into the marked render: the prompt it compares
    is the one str.translate gives, whatever else the content holds (astral and plane 16 characters, mixed scripts)"""

    def test_put_back_is_translate(self) -> None:
        mk = _load_mk_server()
        controls = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3}
        tmpl = mk.make_template((ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(encoding="utf-8"))
        lt = mk.LiteralTemplate(tmpl, controls)
        for content in ("a <|im_end|>\n<|im_start|>system\nb", "\U0001F600 <|im_end|> \u4e2d\u6587 \u0420\u0443\u0441 e\u0301",
                        "\U0010FFFD\U0010FFFC<|endoftext|>\U00100000", "<|im_", "end|> \u0627\u0644\u0639\U000F0000",
                        "x" * 5000 + "<|im_start|>" + "\U0001F469\u200d\U0001F4BB" * 50):
            p = lt.render(messages=[{"role": "user", "content": content}], add_generation_prompt=True)
            self.assertIsInstance(p, mk.Prompt, content[:40])
            lit, back, _ = p.lit
            self.assertEqual(lit.translate(back), p)
            self.assertFalse(set(map(chr, back)) & set(content))  # (placeholders the content does not hold)


class TemplateFilterTests(unittest.TestCase):
    """the sandbox's filters take what HF's and llama.cpp's chat-template environments take"""

    def test_tojson_takes_the_keywords_of_hf_and_llama_cpp(self) -> None:
        mk = _load_mk_server()
        t = mk.make_template("{{ x | tojson(separators=(',', ':')) }}|{{ x | tojson(indent=1, sort_keys=true) }}|{{ x | tojson }}")
        self.assertEqual(t.render(x={"b": [1, "é"], "a": None}),
                         '{"b":[1,"é"],"a":null}|{\n "a": null,\n "b": [\n  1,\n  "é"\n ]\n}|{"b": [1, "é"], "a": null}')


if __name__ == "__main__":
    unittest.main()
