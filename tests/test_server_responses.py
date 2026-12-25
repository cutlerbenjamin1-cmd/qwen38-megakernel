"""The OpenAI Responses API of server/mk_server.py (POST /v1/responses, /v1/responses/input_tokens) without a GPU, against
the fake engines of test_mk_server.py: the request mapping (every input item type, Codex's request), the tool-call round
trip, the streamed event sequence, the non-streamed Response, the errors, the rendered prompt's prefix stability over a
Codex-like exchange (stateless: every turn resends the whole conversation), and the official openai SDK's parsers when
installed."""
import base64
import http.client
import io
import json
import os
import struct
import sys
import tempfile
import time
import types
import unittest
import zlib
from unittest import mock

from test_mk_server import ROOT, _FakeVisionLib, _HttpCase, _ScriptEngine, _load_mk_server

UNSLOTH = (ROOT / "tests" / "templates" / "qwen38_unsloth.jinja").read_text(encoding="utf-8")
ORIGINAL = (ROOT / "tests" / "templates" / "qwen38_original.jinja").read_text(encoding="utf-8")

EXEC = {"type": "function", "name": "exec_command", "description": "Runs a command in a PTY.", "strict": False,
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "yield_time_ms": {"type": "number"}},
                       "required": ["cmd"], "additionalProperties": False}}
AGENTS = {"type": "namespace", "name": "multi_agent_v1", "description": "Tools for sub-agents.", "tools": [
    {"type": "function", "name": "spawn_agent", "description": "Spawns an agent.", "strict": False,
     "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}}]}
PATCH = {"type": "custom", "name": "apply_patch", "description": "Edits files.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"*** Begin Patch\" ..."}}
# Codex CLI 0.163.0's request (harness capture, texts shortened): its base prompt is a developer message, not instructions
CODEX_INPUT = [
    {"type": "message", "id": "msg_1", "role": "developer", "content": [
        {"type": "input_text", "text": "You are a coding agent running in the Codex CLI.\r\n\r\nBe precise.\r\n"}]},
    {"type": "message", "id": "msg_2", "role": "developer", "content": [
        {"type": "input_text", "text": "<skills_instructions>\n## Skills\n</skills_instructions>"},
        {"type": "input_text", "text": "<permissions instructions>\nsandbox_mode is workspace-write.\n</permissions instructions>"}]},
    {"type": "message", "id": "msg_3", "role": "user", "content": [
        {"type": "input_text", "text": "<environment_context>\n  <cwd>C:\\work</cwd>\n</environment_context>"}]},
    {"type": "message", "id": "msg_4", "role": "user", "content": [
        {"type": "input_text", "text": "Create a file named hello.txt containing the word hi, then stop."}]}]


def _codex(items, **kw):
    return {"model": "Qwen3.8-27B-UD-Q4_K_XL.gguf", "input": items, "tools": [EXEC, AGENTS, {"type": "web_search",
            "external_web_access": False}], "tool_choice": "auto", "parallel_tool_calls": True,
            "reasoning": {"summary": "auto"}, "store": False, "stream": True, "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "01a1", "client_metadata": {"turn_id": "t1"}, **kw}


def _call(name, **params):
    """Qwen's markup of a call (values as given: strings raw, others as their JSON text)"""
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _pieces(text, n=3):
    return [text[i:i + n] for i in range(0, len(text), n)]


def _post(port, path, body, timeout=20):
    """(status, Content-Type, body: a JSON object, or a stream's [(event, data)])"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(body) if not isinstance(body, bytes) else body, {"Content-Type": "application/json"})
    r = c.getresponse()
    data, ctype = r.read(), r.getheader("Content-Type")
    c.close()
    if ctype == "text/event-stream":
        events = []
        for block in data.decode().split("\n\n"):
            if block.strip():
                lines = dict(ln.split(": ", 1) for ln in block.split("\n"))
                events.append((lines["event"], json.loads(lines["data"])))
        return r.status, ctype, events
    return r.status, ctype, json.loads(data)


class RequestMappingTests(unittest.TestCase):
    """responses_to_chat: Responses requests as the server's chat requests"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def test_text_parts_are_joined_by_line_breaks_from_the_first_non_empty_one(self) -> None:
        for texts, want in ((["", "a", "", "b"], "a\n\nb"), (["a", "b"], "a\nb"), (["", ""], ""), (["\n", ""], "\n\n")):
            body = {"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": t} for t in texts]}]}
            self.assertEqual(self.mk.responses_to_chat(body, [], mid_system=False)[0]["messages"][0]["content"], want, texts)

    def test_codex_request(self) -> None:
        notes = []
        chat, info = self.mk.responses_to_chat(_codex(CODEX_INPUT), notes, mid_system=False)
        m = chat["messages"]
        self.assertEqual([x["role"] for x in m], ["system", "user", "user"])
        # the two developer messages: one system message, trimmed texts joined by a newline (parts: by newlines too)
        self.assertEqual(m[0]["content"], "You are a coding agent running in the Codex CLI.\r\n\r\nBe precise.\n"
                                          "<skills_instructions>\n## Skills\n</skills_instructions>\n<permissions instructions>\n"
                                          "sandbox_mode is workspace-write.\n</permissions instructions>")
        self.assertEqual(m[2]["content"], CODEX_INPUT[3]["content"][0]["text"])
        self.assertEqual(sorted(chat), ["messages", "stream", "tool_choice", "tools"])
        self.assertEqual((chat["stream"], chat["tool_choice"]), (True, "auto"))
        self.assertEqual([t["function"]["name"] for t in chat["tools"]], ["exec_command", "spawn_agent"])
        self.assertEqual(chat["tools"][0], {"type": "function", "function": {
            "name": "exec_command", "description": "Runs a command in a PTY.", "parameters": EXEC["parameters"]}})
        self.assertEqual(info, {"ns": {"spawn_agent": "multi_agent_v1"}, "custom": set()})
        self.assertEqual(sorted(k for k, _ in notes), ["responses-summary", "responses-tool-web_search"])
        # the unsloth template merges leading system / developer messages the same way: the prompt is unchanged
        tmpl = self.mk.make_template(UNSLOTH)
        sep = [{"role": "system" if x["role"] == "developer" else "user", "content": "\n".join(p["text"] for p in x["content"])}
               for x in CODEX_INPUT]
        self.assertEqual(tmpl.render(messages=m, tools=chat["tools"], add_generation_prompt=True),
                         tmpl.render(messages=sep, tools=chat["tools"], add_generation_prompt=True))
        # Qwen's original template takes one system message and has no developer role
        self.mk.make_template(ORIGINAL).render(messages=m, tools=chat["tools"], add_generation_prompt=True)

    def test_every_input_item_type(self) -> None:
        mk = self.mk
        img = "data:image/png;base64,iVBO"
        items = [
            {"role": "developer", "content": "Be brief."},  # (an easy input message: no type)
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "look: "},
                                                            {"type": "input_image", "image_url": img, "detail": "auto"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": None,
             "content": [{"type": "reasoning_text", "text": "I should read it."}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Reading.", "annotations": [], "logprobs": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "exec_command", "arguments": "{\"cmd\": \"ls\"}"},
            {"type": "function_call", "call_id": "call_2", "name": "spawn_agent", "namespace": "multi_agent_v1",
             "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.txt"},
            {"type": "function_call_output", "call_id": "call_2", "output": [{"type": "input_text", "text": "x"},
                                                                             {"type": "input_text", "text": "y"}]},
            {"type": "reasoning", "summary": [], "encrypted_content": mk.reasoning_seal("Sealed thought.")},
            {"type": "custom_tool_call", "call_id": "call_3", "name": "apply_patch", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_3", "output": "Done!"},
            {"type": "function_call_output", "call_id": "call_4", "output": [{"type": "input_image", "image_url": img}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "S1"}, {"type": "summary_text", "text": "S2"}],
             "encrypted_content": "gAAAAopaque"},  # (another server's: its summary)
            {"type": "message", "role": "assistant", "content": "Next."},
            {"type": "message", "role": "developer", "content": "Mode changed."},  # (mid-conversation)
            {"type": "web_search_call", "id": "ws_1", "status": "completed"}]
        notes = []
        chat, _ = mk.responses_to_chat({"instructions": "You are X.", "input": items, "tools": [EXEC, AGENTS, PATCH]},
                                       notes, mid_system=False)
        want = [{"role": "system", "content": "You are X.\nBe brief."},
                {"role": "user", "content": [{"type": "text", "text": "look: "}, {"type": "image_url", "image_url": {"url": img}}]},
                {"role": "assistant", "content": "Reading.", "reasoning_content": "I should read it.", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "exec_command", "arguments": "{\"cmd\": \"ls\"}"}},
                    {"id": "call_2", "type": "function", "function": {"name": "spawn_agent", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
                {"role": "tool", "tool_call_id": "call_2", "content": "x\ny"},
                {"role": "assistant", "content": "", "reasoning_content": "Sealed thought.", "tool_calls": [
                    {"id": "call_3", "type": "function", "function": {"name": "apply_patch",
                                                                      "arguments": "{\"input\": \"*** Begin Patch\"}"}}]},
                {"role": "tool", "tool_call_id": "call_3", "content": "Done!"},
                {"role": "tool", "tool_call_id": "call_4", "content": [{"type": "image_url", "image_url": {"url": img}}]},
                {"role": "assistant", "content": "Next.", "reasoning_content": "S1\n\nS2"},
                {"role": "user", "content": "Mode changed."}]
        self.assertEqual(chat["messages"], want)
        self.assertEqual(sorted({k for k, _ in notes}), ["responses-item-web_search_call", "responses-mid-system"])
        # a string input is one user message; mid_system: a template that takes it keeps the system message
        self.assertEqual(mk.responses_to_chat({"input": "hi"})[0]["messages"], [{"role": "user", "content": "hi"}])
        late = mk.responses_to_chat({"input": [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}]})[0]
        self.assertEqual([x["role"] for x in late["messages"]], ["user", "system"])

    def test_assistant_items_split_where_the_model_could_not_have_generated_them_together(self) -> None:
        call = {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}
        say = {"type": "message", "role": "assistant", "content": "t"}
        think = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "r"}]}
        for items, n in (([think, say, call, call], 1), ([say, say], 2), ([call, say], 2), ([say, think], 2),
                         ([think, think], 2), ([call, think, call], 2)):
            m = self.mk.responses_to_chat({"input": items})[0]["messages"]
            self.assertEqual(len(m), n, items)

    def test_parameters(self) -> None:
        mk = self.mk
        body = {"input": "hi", "max_output_tokens": 300, "temperature": 0.2, "top_p": 0.9, "top_k": 5, "seed": 3,
                "parallel_tool_calls": False, "tool_choice": "none", "reasoning": {"effort": "low", "summary": None},
                "text": {"format": {"type": "text"}, "verbosity": "medium"}, "store": True, "metadata": {"a": "b"},
                "user": "u", "safety_identifier": "s", "service_tier": "auto", "truncation": "auto", "max_tool_calls": 3,
                "include": ["reasoning.encrypted_content", "web_search_call.action.sources"], "stream_options": {}}
        notes = []
        chat, _ = mk.responses_to_chat(body, notes)
        self.assertEqual({k: v for k, v in chat.items() if k != "messages"}, {
            "stream": False, "max_tokens": 300, "temperature": 0.2, "top_p": 0.9, "top_k": 5, "seed": 3,
            "parallel_tool_calls": False, "tool_choice": "none", "reasoning_effort": "low"})
        self.assertEqual(notes, [])
        mk.responses_to_chat({**body, "text": {"verbosity": "low"}}, notes)
        self.assertEqual([k for k, _ in notes], ["responses-verbosity"])

    def test_what_cannot_be_honoured_is_a_400(self) -> None:
        for bad in ({"input": "x", "previous_response_id": "resp_1"}, {"input": "x", "conversation": "conv_1"},
                    {"input": "x", "background": True}, {"input": "x", "prompt": {"id": "pmpt_1"}}, {"input": 5}, {},
                    {"input": [{"type": "item_reference", "id": "msg_1"}]}, {"input": "x", "tool_choice": "required"},
                    {"input": "x", "tool_choice": {"type": "function", "name": "f"}},
                    {"input": "x", "text": {"format": {"type": "json_schema", "name": "s", "schema": {}}}},
                    {"input": "x", "text": {"format": {"type": "json_object"}}},
                    {"input": "x", "include": ["message.output_text.logprobs"]},
                    {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file_1"}]}]},
                    {"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file_1"}]}]},
                    {"input": [{"role": "user", "content": [{"type": "input_audio"}]}]},
                    {"input": [{"role": "tool", "content": "x"}]}, {"input": ["x"]},
                    {"input": [{"type": "function_call", "call_id": "c", "arguments": "{}"}]},
                    {"input": "x", "tools": [EXEC, EXEC]}, {"input": "x", "tools": [{"type": "function"}]},
                    {"input": "x", "tools": {"type": "function"}}, {"input": "x", "instructions": ["x"]},
                    {"input": "x", "reasoning": "high"}):
            with self.assertRaises(self.mk.BadRequest, msg=str(bad)):
                self.mk.responses_to_chat(bad)
        # (a tool's parameters, in a namespace too: the chat route's text)
        for params in ("{}", [], 0, False):
            for tool in ({"type": "function", "name": "f", "parameters": params},
                         {"type": "namespace", "name": "n", "tools": [{"type": "function", "name": "f", "parameters": params}]}):
                texts = []
                for call in (lambda: self.mk.responses_to_chat({"input": "x", "tools": [tool]}),
                             lambda: self.mk.check_params({"messages": [], "tools": [{"type": "function", "function": {
                                 "name": "f", "parameters": params}}]})):
                    with self.assertRaises(self.mk.BadRequest) as cm:
                        call()
                    texts.append(str(cm.exception))
                self.assertEqual(texts[0], texts[1])
                self.assertIn("f: parameters must be an object", texts[0])
        for tool in ({"type": "function", "name": "f"}, {"type": "function", "name": "f", "parameters": None}):
            self.assertEqual(self.mk.responses_tools([tool], [])[0][0]["function"]["parameters"], {})
        # (top_logprobs reaches check_params, as on the chat path)
        with self.assertRaises(self.mk.BadRequest):
            self.mk.check_params(self.mk.responses_to_chat({"input": "x", "top_logprobs": 3})[0])

    def test_custom_tools_are_functions_with_one_string_input(self) -> None:
        mk = self.mk
        tools, ns, custom = mk.responses_tools([PATCH], [])
        f = tools[0]["function"]
        self.assertEqual((f["name"], f["parameters"]["required"], custom, ns), ("apply_patch", ["input"], {"apply_patch"}, {}))
        self.assertIn(PATCH["format"]["definition"], f["parameters"]["properties"]["input"]["description"])
        item = mk.responses_call("call_9", "apply_patch", json.dumps({"input": "*** Begin Patch\n"}),
                                 {"ns": {}, "custom": custom})
        self.assertEqual(item, {"type": "custom_tool_call", "id": "ctc_9", "call_id": "call_9", "name": "apply_patch",
                                "input": "*** Begin Patch\n", "status": "completed"})

    def test_reasoning_seal(self) -> None:
        mk = self.mk
        text = "Thinking é中 " * 50
        self.assertEqual(mk.reasoning_open(mk.reasoning_seal(text)), text)
        sealed = mk.reasoning_seal(text)
        cut = mk.RESP_REASONING + base64.b64encode(base64.b64decode(sealed[len(mk.RESP_REASONING):])[:-6]).decode()
        for s in (None, "gAAAAB", mk.RESP_REASONING + "!!", mk.RESP_REASONING + "aGk=", 5, cut):  # (cut: truncated)
            self.assertIsNone(mk.reasoning_open(s), s)
        # a zlib stream that inflates past what the model's full context holds: a 400, never a large allocation
        with mock.patch.object(mk, "REASONING_MAX_BYTES", 1 << 20):
            bomb = mk.RESP_REASONING + base64.b64encode(zlib.compress(b"x" * ((1 << 20) + 10))).decode()
            with self.assertRaises(mk.BadRequest):
                mk.reasoning_open(bomb)

    def test_reasoning_budget_is_per_request(self) -> None:
        mk = self.mk
        item = {"type": "reasoning", "summary": [], "encrypted_content": mk.reasoning_seal("y" * 600)}
        user = {"type": "message", "role": "user", "content": "hi"}
        with mock.patch.object(mk, "REASONING_MAX_BYTES", 1000):
            chat, _ = mk.responses_to_chat({"model": "m", "input": [item, user]})
            self.assertEqual(chat["messages"][0]["reasoning_content"], "y" * 600)
            # each item fits alone, together they pass the budget: many small items cannot inflate to gigabytes
            with self.assertRaises(mk.BadRequest):
                mk.responses_to_chat({"model": "m", "input": [item, user, item, user]})

    def test_reasoning_budget_charges_a_failing_stream(self) -> None:
        # a stream whose Adler-32 trailer is bad fails after inflating: it still spends what it inflated, so items that
        # each inflate to most of the budget and then fail cannot repeat that work without end
        mk = self.mk
        with mock.patch.object(mk, "REASONING_MAX_BYTES", 1 << 20):
            z = zlib.compress(b"\0" * (6 << 17))  # (0.75 of the budget)
            bad = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "S"}],
                   "encrypted_content": mk.RESP_REASONING + base64.b64encode(z[:-1] + bytes([z[-1] ^ 1])).decode()}
            user = {"type": "message", "role": "user", "content": "hi"}
            chat, _ = mk.responses_to_chat({"model": "m", "input": [bad, user]})
            self.assertEqual(chat["messages"][0]["reasoning_content"], "S")  # (the summary in its place)
            with self.assertRaises(mk.BadRequest):
                mk.responses_to_chat({"model": "m", "input": [bad, user, bad, user]})
            budget = [1 << 20]
            self.assertIsNone(mk.reasoning_open(bad["encrypted_content"], budget))
            self.assertLessEqual(budget[0], (1 << 20) - (6 << 17))

    def test_the_reasoning_budget_does_not_follow_a_gguf_past_a_real_one(self) -> None:
        f = self.mk.reasoning_max_bytes
        self.assertEqual((f(262144, 256, 32768), f(None, None, 32768), f(4096, 12, 32768)), (262144 * 256, 32768 * 256, 32768 * 12))
        self.assertEqual((f(1 << 40, 1 << 50, 32768), f(1 << 20, 1 << 10, 8)), (1 << 30, 1 << 30))

    def test_gguf_text_limits(self) -> None:
        mk = self.mk

        def s(b):
            return struct.pack("<Q", len(b)) + b
        kv = [s(b"general.architecture") + struct.pack("<I", 8) + s(b"qwen35"),
              s(b"llama.context_length") + struct.pack("<II", 4, 4096),  # (another architecture's: ignored)
              s(b"qwen35.context_length") + struct.pack("<II", 4, 262144),
              s(b"tokenizer.ggml.scores") + struct.pack("<IIQ3f", 9, 6, 3, 0, 0, 0),
              s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + s(b"a") + s("ĠĠĠ".encode())
              + s(b"<|im_start|>")]
        fd, path = tempfile.mkstemp(suffix=".gguf")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
            self.assertEqual(mk.gguf_text_limits(path), (262144, 12))
            with open(path, "r+b") as f:  # (truncated inside the token list: what was read before it)
                f.truncate(len(b"GGUF") + 20 + sum(map(len, kv[:4])) + 30)
            self.assertEqual(mk.gguf_text_limits(path), (262144, None))
            with open(path, "wb") as f:
                f.write(b"not a gguf file")
            self.assertEqual(mk.gguf_text_limits(path), (None, None))
        finally:
            os.remove(path)
        self.assertEqual(mk.gguf_text_limits(path), (None, None))


def _items(events):
    """the output items of a stream's output_item.done events, by output_index"""
    return {d["output_index"]: d["item"] for n, d in events if n == "response.output_item.done"}


class ResponsesHttpTests(_HttpCase):
    """POST /v1/responses (+ stream) and /v1/responses/input_tokens over the chat path"""

    THINK = "The user wants a file.\n</think>\n\n"
    WRITE = _call("exec_command", cmd="Set-Content hello.txt hi")
    REPLY = THINK + "Creating it.\n\n" + WRITE

    def serve_unsloth(self, pieces, **kw):
        srv, http_ = self.serve(_ScriptEngine(pieces, **kw))
        srv.template = self.mk.make_template(UNSLOTH)
        return srv, http_

    def check_stream(self, events):
        """the stream's invariants (what Codex and the openai SDK rely on); returns the final response"""
        names = [n for n, _ in events]
        self.assertEqual(names[:2], ["response.created", "response.in_progress"])
        self.assertIn(names[-1], ("response.completed", "response.incomplete", "response.failed"))
        self.assertEqual([d["sequence_number"] for _, d in events], list(range(len(events))))
        for n, d in events:
            self.assertEqual(d["type"], n)
        final = events[-1][1]["response"]
        self.assertEqual({d["response"]["id"] for n, d in events if "response" in d}, {final["id"]})
        added, done, opened = {}, {}, None
        for n, d in events:
            if n == "response.output_item.added":
                self.assertIsNone(opened, "an item opened before the previous one was done")
                self.assertEqual(d["output_index"], len(added))
                added[d["output_index"]], opened = d["item"], d["output_index"]
            elif n == "response.output_item.done":
                self.assertEqual(d["output_index"], opened)
                self.assertEqual((d["item"]["type"], d["item"]["id"]), (added[opened]["type"], added[opened]["id"]))
                done[opened], opened = d["item"], None
            elif "output_index" in d:  # (a content event: for the open item, by its id)
                self.assertEqual((d["output_index"], d["item_id"]), (opened, added[opened]["id"]), n)
        if final["status"] != "failed":
            self.assertIsNone(opened)
            self.assertEqual(final["output"], [done[i] for i in sorted(done)])
        # deltas add up to the done texts
        for i, item in done.items():
            deltas = "".join(d.get("delta", "") for n, d in events if d.get("output_index") == i and n.endswith(".delta"))
            whole = {"reasoning": lambda x: x["content"][0]["text"], "message": lambda x: x["content"][0]["text"],
                     "function_call": lambda x: x["arguments"], "custom_tool_call": lambda x: x["input"]}[item["type"]](item)
            self.assertEqual(deltas, whole, item["type"])
        return final

    def test_two_tools_of_one_name_are_a_400_while_another_request_has_the_engine(self) -> None:
        # (the request is converted before the engine's lock, its names checked with a set: a list scan of 50,000 tools
        # takes ~60 s)
        srv, http_ = self.serve_unsloth(_pieces("ok"))
        tools = [{"type": "function", "name": f"t{i}", "parameters": {}} for i in range(50_000)]
        tools.append({"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "t7"}]})
        with srv.lock:
            status, _, o = _post(http_.port, "/v1/responses", {"input": "hi", "tools": tools, "stream": False}, timeout=10)
        self.assertEqual(status, 400, o)
        self.assertIn("two tools are named 't7'", o["error"]["message"])
        self.assertEqual((srv.counters()["requests_bad"], srv.counters()["requests_failed"]), (1, 0))

    def test_inflated_reasoning_counts_toward_the_in_flight_budget(self) -> None:
        # (encrypted_content is inflated before the engine's lock, and on the count route without it: what it inflates to
        # is charged to MK_MAX_INFLIGHT_MB with the body, so requests waiting for the engine cannot each hold a whole
        # context's worth of reasoning; the plain template leaves the reasoning out of the prompt)
        _, http_ = self.serve(_ScriptEngine(_pieces("ok")))
        mib = 1 << 20
        budget = http_.httpd.bodies = self.mk.BodyBudget(4 * mib)
        user = {"type": "message", "role": "user", "content": "hi"}
        item = {"type": "reasoning", "summary": [], "encrypted_content": self.mk.reasoning_seal("z" * (5 * mib))}
        body = json.dumps({"input": [user, item, user], "stream": False}).encode()

        def post(path):
            c = http.client.HTTPConnection("127.0.0.1", http_.port, timeout=20)
            c.request("POST", path, body, {"Content-Type": "application/json"})
            r = c.getresponse()
            out = (r.status, r.getheader("Retry-After"), json.loads(r.read()))
            c.close()
            return out

        def settled(n):  # (released in do_POST's finally, after the reply is written)
            end = time.monotonic() + 5
            while budget.used != n and time.monotonic() < end:
                time.sleep(0.01)
            self.assertEqual(budget.used, n)
        self.assertTrue(budget.charge(2 * mib))  # (another request's body)
        for path in ("/v1/responses", "/v1/responses/input_tokens"):
            status, retry, o = post(path)
            self.assertEqual((status, retry, o["error"]["type"]), (503, "5", "unavailable_error"), o)
            self.assertIn("MK_MAX_INFLIGHT_MB", o["error"]["message"])
            settled(2 * mib)
        budget.release(2 * mib)
        # alone, a request gets its reasoning past the budget (it is bounded by REASONING_MAX_BYTES itself)
        status, _, o = post("/v1/responses")
        self.assertEqual((status, o["status"]), (200, "completed"), o)
        settled(0)
        status, _, o = post("/v1/responses/input_tokens")
        self.assertEqual((status, o["object"]), (200, "response.input_tokens"), o)
        settled(0)

    def test_non_streamed_response(self) -> None:
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY))
        body = _codex(CODEX_INPUT, stream=False)
        status, ctype, o = _post(http_.port, "/v1/responses", body)
        self.assertEqual((status, ctype), (200, "application/json"), o)
        self.assertEqual((o["object"], o["status"], o["model"], o["store"], o["error"], o["incomplete_details"]),
                         ("response", "completed", "test", False, None, None))
        self.assertTrue(o["id"].startswith("resp_"))
        self.assertEqual([x["type"] for x in o["output"]], ["reasoning", "message", "function_call"])
        rs, msg, fc = o["output"]
        self.assertEqual((rs["summary"], rs["content"], self.mk.reasoning_open(rs["encrypted_content"])),
                         ([], [{"type": "reasoning_text", "text": "The user wants a file."}], "The user wants a file."))
        self.assertEqual((msg["role"], msg["status"], msg["content"]), ("assistant", "completed", [
            {"type": "output_text", "text": "Creating it.", "annotations": [], "logprobs": []}]))
        self.assertEqual((fc["name"], json.loads(fc["arguments"]), fc["status"], fc["call_id"][:5], fc["id"][:3]),
                         ("exec_command", {"cmd": "Set-Content hello.txt hi"}, "completed", "call_", "fc_"))
        self.assertNotIn("namespace", fc)
        u = o["usage"]
        n = len(srv.render(self.mk.responses_to_chat(body)[0])[0])  # (a character tokenizer)
        pieces = _pieces(self.REPLY)
        think = next(k for k in range(len(pieces)) if "</think>" in "".join(pieces[:k]))  # (to the one that ends it)
        self.assertEqual(u, {"input_tokens": n, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                             "output_tokens": len(pieces) + 1, "output_tokens_details": {"reasoning_tokens": think},
                             "total_tokens": n + len(pieces) + 1})
        self.assertEqual((o["tools"], o["parallel_tool_calls"], o["tool_choice"], o["reasoning"]),
                         (body["tools"], True, "auto", {"effort": None, "summary": "auto"}))
        # without include: no encrypted_content
        _, _, o = _post(http_.port, "/v1/responses", {**body, "include": []})
        self.assertIsNone(o["output"][0]["encrypted_content"])

    def test_streamed_events(self) -> None:
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY))
        status, ctype, ev = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
        self.assertEqual((status, ctype), (200, "text/event-stream"))
        final = self.check_stream(ev)
        self.assertEqual(final["status"], "completed")
        names = [n for n, _ in ev if not n.endswith(".delta")]
        self.assertEqual(names, [
            "response.created", "response.in_progress",
            "response.output_item.added", "response.content_part.added", "response.reasoning_text.done",
            "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.content_part.added", "response.output_text.done",
            "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.function_call_arguments.done", "response.output_item.done",
            "response.completed"])
        _, _, whole = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT, stream=False))
        strip = ("id", "call_id", "encrypted_content")
        self.assertEqual([{k: v for k, v in x.items() if k not in strip} for x in final["output"]],
                         [{k: v for k, v in x.items() if k not in strip} for x in whole["output"]])
        self.assertEqual(final["usage"]["output_tokens"], whole["usage"]["output_tokens"])
        rs = final["output"][0]
        self.assertEqual(self.mk.reasoning_open(rs["encrypted_content"]), rs["content"][0]["text"])
        added = [d["item"] for n, d in ev if n == "response.output_item.added"]
        self.assertEqual([(x["type"], x["status"]) for x in added], [("reasoning", "in_progress"), ("message", "in_progress"),
                                                                      ("function_call", "in_progress")])
        self.assertEqual(added[2]["arguments"], "")

    def test_a_namespaced_function_and_a_custom_tool(self) -> None:
        text = self.THINK + _call("spawn_agent", message="go") + "\n" + _call("apply_patch", input="*** Begin Patch\n*** End Patch")
        srv, http_ = self.serve_unsloth(_pieces(text))
        body = _codex(CODEX_INPUT, tools=[EXEC, AGENTS, PATCH])
        _, _, ev = _post(http_.port, "/v1/responses", body)
        final = self.check_stream(ev)
        fc, ctc = final["output"][1:]
        self.assertEqual((fc["type"], fc["name"], fc["namespace"], json.loads(fc["arguments"])),
                         ("function_call", "spawn_agent", "multi_agent_v1", {"message": "go"}))
        self.assertEqual((ctc["type"], ctc["name"], ctc["input"]), ("custom_tool_call", "apply_patch", "*** Begin Patch\n*** End Patch"))
        names = [n for n, _ in ev]
        self.assertEqual(names.count("response.custom_tool_call_input.done"), 1)
        self.assertNotIn("response.function_call_arguments.delta",
                         [n for n, d in ev if d.get("output_index") == 2])
        _, _, o = _post(http_.port, "/v1/responses", {**body, "stream": False})
        self.assertEqual([(x["type"], x.get("namespace"), x.get("input")) for x in o["output"][1:]],
                         [("function_call", "multi_agent_v1", None), ("custom_tool_call", None, "*** Begin Patch\n*** End Patch")])

    def test_max_output_tokens_is_incomplete(self) -> None:
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY))
        body = _codex(CODEX_INPUT, max_output_tokens=12)
        _, _, ev = _post(http_.port, "/v1/responses", body)
        final = self.check_stream(ev)
        self.assertEqual((ev[-1][0], final["status"], final["incomplete_details"]),
                         ("response.incomplete", "incomplete", {"reason": "max_output_tokens"}))
        _, _, o = _post(http_.port, "/v1/responses", {**body, "stream": False})
        self.assertEqual((o["status"], o["incomplete_details"], o["usage"]["output_tokens"]),
                         ("incomplete", {"reason": "max_output_tokens"}, 12))
        # a call cut by max_output_tokens: started in the stream, done as incomplete, its markup returned as text
        cut = len(_pieces(self.THINK + "Creating it.\n\n")) + 16  # (inside its first parameter)
        _, _, ev = _post(http_.port, "/v1/responses", {**body, "max_output_tokens": cut})
        final = self.check_stream(ev)
        self.assertEqual([(x["type"], x["status"]) for x in final["output"]],
                         [("reasoning", "completed"), ("message", "completed"), ("function_call", "incomplete")])

    def test_a_complete_call_with_a_started_call_left_open_is_incomplete(self) -> None:
        """a complete call, then one started and left open (the end of generation inside it): incomplete with
        max_output_tokens, as a cut by max_output_tokens, streamed and not; the complete call is still returned"""
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY + "\n" + self.WRITE[:40]))
        body = _codex(CODEX_INPUT)
        _, _, ev = _post(http_.port, "/v1/responses", body)
        final = self.check_stream(ev)
        self.assertEqual((ev[-1][0], final["status"], final["incomplete_details"]),
                         ("response.incomplete", "incomplete", {"reason": "max_output_tokens"}))
        self.assertEqual([(x["type"], x["status"]) for x in final["output"]],
                         [("reasoning", "completed"), ("message", "completed"), ("function_call", "completed"),
                          ("function_call", "incomplete")])
        _, _, o = _post(http_.port, "/v1/responses", {**body, "stream": False})
        self.assertEqual((o["status"], o["incomplete_details"], [x["type"] for x in o["output"]]),
                         ("incomplete", {"reason": "max_output_tokens"}, ["reasoning", "message", "function_call"]))

    def test_errors(self) -> None:
        srv, http_ = self.serve_unsloth(["ok"])
        for body in ({"input": "x", "previous_response_id": "resp_1"}, {"input": "x", "tool_choice": "required"},
                     {"input": "x", "text": {"format": {"type": "json_schema"}}}, {"input": "x", "n": 2, "top_logprobs": 2},
                     {"input": "x", "max_output_tokens": "x"}, {"input": "x", "temperature": "hot"}):
            for stream in (False, True):
                status, ctype, o = _post(http_.port, "/v1/responses", {**body, "stream": stream})
                self.assertEqual((status, ctype, sorted(o["error"]), o["error"]["type"], o["error"]["code"]),
                                 (400, "application/json", ["code", "message", "param", "type"], "invalid_request_error", None), body)
        status, _, o = _post(http_.port, "/v1/responses", b"[1]")
        self.assertEqual((status, o["error"]["type"], o["error"]["code"]), (400, "invalid_request_error", None))
        for path in ("/v1/responses/compact", "/responses/compact"):
            status, _, o = _post(http_.port, path, {"input": "x"})
            self.assertEqual((status, o["error"]["type"], o["error"]["code"]), (501, "not_supported", None))
        # a prompt over the context: OpenAI's code, before the stream starts
        srv.args.ctx = 100
        for stream in (False, True):
            status, _, o = _post(http_.port, "/v1/responses", {"input": "x" * 200, "stream": stream})
            self.assertEqual((status, o["error"]["code"], o["error"]["n_ctx"]), (400, "context_length_exceeded", 100))
        srv.args.ctx = 4096
        # an engine failure once the stream has started: response.failed (Codex retries a server_error)
        srv.eng = _ScriptEngine(_pieces(self.REPLY), fail_at=3)
        _, _, ev = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
        final = self.check_stream(ev)
        self.assertEqual((ev[-1][0], final["status"], final["error"]["code"]), ("response.failed", "failed", "server_error"))
        self.assertIn("no finite logit", final["error"]["message"])
        srv.eng = _ScriptEngine(_pieces(self.REPLY), fail_at=3)
        status, _, o = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT, stream=False))
        self.assertEqual((status, o["error"]["type"]), (500, "server_error"))

    def test_a_long_prefill_sends_in_progress_events(self) -> None:
        class SlowPrefill(_ScriptEngine):  # (1.2 s of prefill, its progress readable meanwhile)
            t0 = None

            def prefill(self, toks, ck_at=-1, cks=(), images=()):
                self.t0 = time.monotonic()
                time.sleep(1.2)
                return super().prefill(toks, ck_at, cks, images)

            def prefill_progress(self):
                return (int((time.monotonic() - self.t0) * 1000) if self.t0 else 0, 2000)
        srv, http_ = self.serve(SlowPrefill(_pieces(self.REPLY)))
        srv.template = self.mk.make_template(UNSLOTH)
        with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.3):
            _, _, ev = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
        self.check_stream(ev)
        names = [n for n, _ in ev]
        first = names.index("response.output_item.added")
        self.assertGreaterEqual(names[:first].count("response.in_progress"), 3, names[:first])
        self.assertEqual(set(names[1:first]), {"response.in_progress"})

    def test_a_long_image_encode_sends_in_progress_events(self) -> None:
        class SlowEncode(_FakeVisionLib):  # (1.2 s of CPU encoding before the prefill; the prefill itself is instant)
            def mkv_image_encode(self, ctx, h):
                time.sleep(1.2)
                return super().mkv_image_encode(ctx, h)
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY))
        v = object.__new__(self.mk.Vision)
        v.L, v.ctx, v.cache, v.cache_max = SlowEncode(), 1, {}, 8
        srv.vision, srv.vis_start, srv.vis_end, srv.img_pad = v, 1001, 1002, 1003
        img = "data:image/png;base64," + base64.b64encode(b"png").decode()
        items = CODEX_INPUT + [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": img}]}]
        with mock.patch.object(self.mk, "RESP_KEEPALIVE_S", 0.3):
            _, _, ev = _post(http_.port, "/v1/responses", _codex(items))
        self.check_stream(ev)
        names = [n for n, _ in ev]
        first = names.index("response.output_item.added")
        self.assertGreaterEqual(names[:first].count("response.in_progress"), 3, names[:first])  # (at 0, ~0.5, ~1 s)
        self.assertEqual(set(names[1:first]), {"response.in_progress"})

    def test_input_tokens(self) -> None:
        srv, http_ = self.serve_unsloth(["ok"])
        body = _codex(CODEX_INPUT)
        for path in ("/v1/responses/input_tokens", "/responses/input_tokens"):
            status, _, o = _post(http_.port, path, body)
            self.assertEqual((status, o), (200, {"object": "response.input_tokens", "input_tokens": len(
                srv.render(self.mk.responses_to_chat(body)[0])[0])}))
        status, _, o = _post(http_.port, "/v1/responses/input_tokens", {"input": "x", "conversation": "c"})
        self.assertEqual((status, o["error"]["type"]), (400, "invalid_request_error"))

    def test_console_lines(self) -> None:
        srv, http_ = self.serve_unsloth(_pieces(self.REPLY))
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err), mock.patch.object(self.mk, "CON", self.mk.Console()):
            _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
            _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
        lines = [ln.split(" ", 2)[2] for ln in err.getvalue().splitlines() if ln.startswith("[mk-server] ")]
        n = int(lines[2].split()[0][1:])
        self.assertTrue(lines[0].startswith("warning: Responses reasoning summaries are not generated"), lines)
        self.assertTrue(lines[1].startswith("warning: Responses tool type 'web_search' is not supported"), lines)
        self.assertRegex(lines[2], rf"^#{n} responses stream 'Qwen3.8-27B-UD-Q4_K_XL.gguf': [\d,]+ tok, 3 messages, 2 tools "
                                   r"\| thinking \| temp 1 top_p 0.95 top_k 20 min_p 0$")
        self.assertRegex(lines[3], rf"^#{n} prompt: 0 cached \+ [\d,]+ prefilled")
        self.assertRegex(lines[4], rf"^#{n} reply: .* \| thinking \d+, answer \d+, tool call \d+ \| .*finish tool_calls \(1 call\)")
        self.assertRegex(lines[5], rf"^#{n + 1} responses stream")  # (the warnings: once)


class PrefixStabilityTests(_HttpCase):
    """Codex is stateless: every turn resends the whole conversation (its output items as received, the tool outputs,
    new user messages). Turn N+1's rendered prompt must begin with turn N's prompt followed by turn N's reply as it
    was generated, so the engine reuses all of it (here: a character tokenizer and the unsloth template)"""

    REPLIES = ["The user wants hello.txt.\n</think>\n\n" + _call("exec_command", cmd="Set-Content hello.txt hi"),
               "It worked.\n</think>\n\nCreated hello.txt containing hi.",
               "Add mean_abs.\n</think>\n\nAdding it.\n\n" + _call("exec_command", cmd="type calc.py", yield_time_ms=10000)
               + "\n" + _call("spawn_agent", message="write the test"),
               "Both done.\n</think>\n\nDone."]

    def _exchange(self, keep):
        """runs the 4 turns (a follow-up user message before the third); keep(item) -> the item Codex sends back.
        Returns [(prompt text, the response)]"""
        srv, http_ = self.serve(_ScriptEngine([]))
        srv.template = self.mk.make_template(UNSLOTH)
        items, out = list(CODEX_INPUT), []
        for k, reply in enumerate(self.REPLIES):
            if k == 2:
                items.append({"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "Now add mean_abs(values) to calc.py with a test."}]})
            srv.eng.pieces = [p.encode() for p in _pieces(reply)]
            body = _codex(items)
            prompt = srv.render(self.mk.responses_to_chat(body)[0])[0]
            _, _, ev = _post(http_.port, "/v1/responses", body)
            out.append((prompt, ev[-1][1]["response"]))
            done = list(_items(ev).values())
            items += [keep(item) for item in done]
            items += [{"type": "function_call_output", "call_id": item["call_id"], "output": "Exit code: 0\nOutput:\n"}
                      for item in done if item["type"] == "function_call"]
        return out

    def check(self, out):
        for k in range(1, len(out)):
            prev, cur = out[k - 1][0], out[k][0]
            self.assertTrue(cur.startswith(prev + self.REPLIES[k - 1] + "<|im_end|>\n"), (k, cur[len(prev):len(prev) + 300]))
            self.assertEqual(out[k][1]["usage"]["input_tokens_details"]["cached_tokens"], len(prev), k)
            self.assertEqual(out[k][1]["usage"]["input_tokens"], len(cur), k)

    def test_codex_like_exchange(self) -> None:
        out = self._exchange(lambda item: item)
        self.check(out)
        self.assertEqual([[x["type"] for x in r["output"]] for _, r in out], [
            ["reasoning", "function_call"], ["reasoning", "message"],
            ["reasoning", "message", "function_call", "function_call"], ["reasoning", "message"]])

    def test_reasoning_returned_only_as_encrypted_content(self) -> None:
        def keep(item):
            if item["type"] == "reasoning":
                return {"type": "reasoning", "id": item["id"], "summary": [], "encrypted_content": item["encrypted_content"]}
            return {k: v for k, v in item.items() if k != "status"}
        self.check(self._exchange(keep))

    def test_the_original_template_too(self) -> None:
        srv, http_ = self.serve(_ScriptEngine(_pieces(self.REPLIES[0])))
        srv.template = self.mk.make_template(ORIGINAL)
        status, _, ev = _post(http_.port, "/v1/responses", _codex(CODEX_INPUT))
        self.assertEqual((status, ev[-1][0]), (200, "response.completed"))


class RenderPrefixStabilityTests(unittest.TestCase):
    """what every agent turn's cache reuse rests on, per API (chat completions, Anthropic Messages, Responses), template
    and thinking on / off: turn N's rendered prompt + its reply as generated + <|im_end|> begins turn N+1's prompt, the
    client's next request built from what the server returned (reasoning back as reasoning_content / thinking blocks /
    encrypted_content, tool calls back as tool_calls / tool_use / function_call items, typed arguments, a control text
    inside an argument). preserve_thinking false drops an earlier turn's reasoning, as documented: it diverges there"""

    TOOLS = [{"type": "function", "function": {"name": "run", "description": "run a command", "parameters": {
        "type": "object", "properties": {"cmd": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"},
                                         "mixed": {"type": ["integer", "string"]}}, "required": ["cmd"]}}}]
    # (reasoning, content, tool calls) of each turn's reply
    SHAPES = [("I will run it.", "", [("run", {"cmd": "ls -la\nwc -l x", "n": 3})]),
              ("Two calls now.", "Let me check two things.",
               [("run", {"cmd": "pwd"}), ("run", {"cmd": "id", "opts": {"a": 1, "b": [1, 2]}})]),
              ("Mixed types.", "", [("run", {"cmd": "echo <|im_end|> hi", "mixed": 7}), ("run", {"cmd": "x", "mixed": "abc"})]),
              ("Done thinking.", "All done: the answer is 42.", []),
              ("More.", "", [("run", {"cmd": "  leading and trailing spaces  "})]),
              ("Final.", "Bye.", [])]

    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = _load_mk_server()

    def server(self, src, kwargs):
        mk = self.mk

        class Srv(mk.PromptMixin):
            vision, video_ok = None, False

            def warn_once(self, key, msg):
                pass
        srv = Srv()
        tmpl = mk.make_template(src)
        srv.template_src, srv.effort_high = src, mk.effort_high(tmpl)
        srv.template = mk.LiteralTemplate(tmpl, {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3})
        srv.args = types.SimpleNamespace(chat_template_kwargs=kwargs or {})
        return srv

    @staticmethod
    def generated(think, reasoning, content, calls):
        """the model's text for a reply, as the template renders that turn back"""
        s = (reasoning + "\n</think>\n\n") if think else ""
        s += content
        for i, (name, args) in enumerate(calls):
            s += ("\n\n" if content and i == 0 else "\n" if i else "") + f"<tool_call>\n<function={name}>\n"
            for k, v in args.items():
                s += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
            s += "</function>\n</tool_call>"
        return s

    def turns(self, src, think, proto, kwargs=None):
        """the steps at which turn N's prompt + reply is not a prefix of turn N+1's: [(step, char)]"""
        mk, srv, result = self.mk, self.server(src, kwargs), "ok\nline2"
        chat = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "do it"}]
        anth = {"model": "m", "max_tokens": 100, "system": "You are helpful.", "messages": [{"role": "user", "content": "do it"}],
                "tools": [{"name": "run", "description": "run a command", "input_schema": self.TOOLS[0]["function"]["parameters"]}]}
        if think:
            anth["thinking"] = {"type": "enabled"}
        resp = {"model": "m", "instructions": "You are helpful.", "input": [{"type": "message", "role": "user", "content": "do it"}],
                "tools": [{"type": "function", **self.TOOLS[0]["function"]}], "include": ["reasoning.encrypted_content"],
                "reasoning": {"effort": "high" if think else "none"}}
        mid = mk.takes_mid_system(srv.template)
        bad, prev = [], None
        for step, (reasoning, content, calls) in enumerate(self.SHAPES):
            body = (dict(tools=self.TOOLS, chat_template_kwargs={"enable_thinking": think}, messages=chat) if proto == "chat"
                    else mk.anthropic_to_chat(anth, [], mid) if proto == "anthropic"
                    else dict(mk.responses_to_chat(resp, [], mid)[0]))
            text, thinking, _ = srv.render(body)
            if prev is not None and not text.startswith(prev):
                bad.append((step, next((i for i, (a, b) in enumerate(zip(prev, text)) if a != b), len(text))))
            gen = self.generated(thinking, reasoning, content, calls)
            prev = str(text) + gen + "<|im_end|>"
            parser = mk.OutputParser(thinking, self.TOOLS)
            out = parser.feed(gen, final=True)
            r = "".join(t for k, t in out if k == "reasoning").strip()
            c = "".join(t for k, t in out if k == "content")
            pcalls = parser.calls
            self.assertEqual(len(pcalls), len(calls), (proto, step))
            if proto == "chat":
                m = {"role": "assistant", "content": c or None, **({"reasoning_content": r} if r else {}),
                     **({"tool_calls": pcalls} if pcalls else {})}
                chat = chat + [m] + [{"role": "tool", "tool_call_id": tc["id"], "content": result} for tc in pcalls]
                chat += [] if pcalls else [{"role": "user", "content": "next question"}]
            elif proto == "anthropic":
                uses = [mk.anthropic_tool_use(x) for x in pcalls]
                blocks = ([{"type": "thinking", "thinking": r, "signature": ""}] if r else []) + \
                         ([{"type": "text", "text": c}] if c else []) + uses
                anth["messages"] = anth["messages"] + [{"role": "assistant", "content": blocks}, {"role": "user", "content": (
                    [{"type": "tool_result", "tool_use_id": u["id"], "content": result} for u in uses] or "next question")}]
            else:
                items = []
                if r:  # (Codex sends the reasoning back as encrypted_content only)
                    items.append({k: v for k, v in mk.responses_reasoning(r, "rs_1", True).items() if k != "content"})
                if c:
                    items.append(mk.responses_message(c, "msg_1"))
                info = {"ns": {}, "custom": set()}
                items += [mk.responses_call(x["id"], x["function"]["name"], x["function"]["arguments"], info) for x in pcalls]
                items += [{"type": "function_call_output", "call_id": x["id"], "output": result} for x in pcalls]
                items += [] if pcalls else [{"type": "message", "role": "user", "content": "next question"}]
                resp["input"] = resp["input"] + items
        return bad

    def test_each_turn_begins_with_the_last_one_and_its_reply(self) -> None:
        for src in (UNSLOTH, ORIGINAL):
            for proto in ("chat", "anthropic", "responses"):
                for think in (True, False):
                    self.assertEqual(self.turns(src, think, proto), [], (src[:40], proto, think))
            # (preserve_thinking false: the reasoning of the turn before the last user message is dropped)
            self.assertEqual([step for step, _ in self.turns(src, True, "chat", {"preserve_thinking": False})], [4])


class OpenAISdkTests(_HttpCase):
    """the official openai SDK (a strict stream accumulator) reads the responses, streamed and not"""

    def test_openai_sdk(self) -> None:
        try:
            import openai
        except ImportError:
            self.skipTest("openai is not installed")
        reply = ResponsesHttpTests.REPLY + "\n" + _call("spawn_agent", message="go")
        srv, http_ = self.serve(_ScriptEngine(_pieces(reply)))
        srv.template = self.mk.make_template(UNSLOTH)
        client = openai.OpenAI(base_url=f"http://127.0.0.1:{http_.port}/v1", api_key="x", max_retries=0)
        self.addCleanup(client.close)
        kw = {k: v for k, v in _codex(CODEX_INPUT).items() if k not in ("stream", "client_metadata")}
        kw["tools"] = [EXEC, AGENTS]  # (the SDK's tool types; web_search is dropped by the server anyway)
        whole = client.responses.create(**kw)
        self.assertEqual([x.type for x in whole.output], ["reasoning", "message", "function_call", "function_call"])
        self.assertEqual(whole.output_text, "Creating it.")
        self.assertEqual((whole.output[3].name, whole.output[3].namespace), ("spawn_agent", "multi_agent_v1"))
        self.assertEqual(whole.usage.output_tokens_details.reasoning_tokens, srv.reasoning_tokens)
        with client.responses.stream(**kw) as stream:
            kinds = [e.type for e in stream]
            final = stream.get_final_response()
        self.assertEqual(kinds[0], "response.created")
        self.assertEqual([x.type for x in final.output], [x.type for x in whole.output])
        self.assertEqual(final.output_text, whole.output_text)
        self.assertEqual([json.loads(x.arguments) for x in final.output[2:]], [json.loads(x.arguments) for x in whole.output[2:]])
        self.assertEqual(final.output[0].content[0].text, whole.output[0].content[0].text)
        raw = list(client.responses.create(**kw, stream=True))
        self.assertEqual(raw[-1].type, "response.completed")
        # the stream's items go back as input, as a stateless client sends them
        nxt = client.responses.create(**{**kw, "input": CODEX_INPUT + [x.model_dump(exclude_none=True) for x in final.output] + [
            {"type": "function_call_output", "call_id": final.output[2].call_id, "output": "ok"},
            {"type": "function_call_output", "call_id": final.output[3].call_id, "output": "ok"}]})
        self.assertEqual(nxt.status, "completed")
        self.assertGreater(nxt.usage.input_tokens_details.cached_tokens, 0)
        if not hasattr(client.responses, "input_tokens"):  # (a visible skip: MK_TESTS_NO_SKIP fails it)
            self.skipTest(f"openai {openai.__version__} has no responses.input_tokens")
        tc = client.responses.input_tokens.count(model="m", input="hi")
        self.assertEqual(tc.input_tokens, len(srv.render({"messages": [{"role": "user", "content": "hi"}]})[0]))


if __name__ == "__main__":
    unittest.main()
