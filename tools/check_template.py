#!/usr/bin/env python3
"""Hold src/chat.c's renderer against the checkpoint's own Jinja chat template.

Every case below is rendered twice - by the template, read out of the GGUF at run time
(so no control-token text lives in this file), under the settings transformers renders
chat templates with, and by bin/render_dump - and the two prompts must be the same
bytes. A mismatch prints where they part.

    python3 tools/check_template.py <volume1.gguf> [bin/render_dump]
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import jinja2
from jinja2.ext import Extension
from jinja2 import nodes


def gguf_str(path, key):
    """One string value out of a GGUF header."""
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    o = 4 + 4
    nt, nkv = struct.unpack_from("<QQ", buf, o)
    o += 16

    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]
        return buf[o + 8:o + 8 + n].decode("utf-8"), o + 8 + n

    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t, o):
        if t == 8:
            return rstr(o)[1]
        if t == 9:
            et, n = struct.unpack_from("<IQ", buf, o)
            o += 12
            if et == 8:
                for _ in range(n):
                    o = rstr(o)[1]
                return o
            return o + size[et] * n
        return o + size[t]

    for _ in range(nkv):
        k, o = rstr(o)
        t = struct.unpack_from("<I", buf, o)[0]
        o += 4
        if k == key and t == 8:
            return rstr(o)[0]
        o = skip(t, o)
    raise KeyError(key)


class Generation(Extension):
    """transformers' {% generation %} block: it only marks assistant tokens, so for a
    prompt it renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys)


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from disk.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "absolute path"},
            "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"function": {"name": "list_dir", "parameters": {"type": "object", "properties": {}}}},
    {"name": "grep", "description": "Search.", "parameters": {"type": "object"}},
]

CASES = {
    "plain": {"messages": [{"role": "user", "content": "Hello there."}]},
    "multi_turn_low": {
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": "You are terse.\n"},
            {"role": "user", "content": "  What is 2+2?  "},
            {"role": "assistant", "reasoning_content": "\nSimple sum.\n", "content": " 4 "},
            {"role": "user", "content": "And 3+3?"}]},
    "effort_off": {
        "enable_thinking": False,
        "messages": [{"role": "user", "content": "Name a colour."}]},
    "xhigh_developer": {
        "reasoning_effort": "xhigh",
        "messages": [
            {"role": "user", "content": "Start."},
            {"role": "assistant", "content": "Ok."},
            {"role": "developer", "content": "Be careful now."},
            {"role": "user", "content": [{"type": "text", "text": "part one, "},
                                         {"type": "text", "text": "part two"}]}]},
    "no_preserve": {
        "preserve_thinking": False,
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "reasoning_content": "old thought", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "reasoning_content": "new thought", "content": "a2"},
            {"role": "user", "content": "q3"}]},
    "tools_reordered": {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Read two files."},
            {"role": "assistant", "reasoning_content": "Two reads.", "content": "",
             "tool_calls": [
                 {"id": "c1", "type": "function",
                  "function": {"name": "read_file", "arguments": {"path": "/a", "limit": 10}}},
                 {"id": "c2", "type": "function",
                  "function": {"name": "read_file", "arguments": {"path": "/b"}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "B contents"},
            {"role": "tool", "tool_call_id": "c1", "content": "A contents"},
            {"role": "assistant", "content": "Both read.",
             "tool_calls": [{"id": "c3", "function": {"name": "list_dir", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "zz", "content": "unresolved id"},
            {"role": "user", "content": "Thanks."}]},
}


def main():
    vol = sys.argv[1]
    dump = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "bin", "render_dump")
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    # CHAT_TEMPLATE_FILE: hold the renderer against a template saved beside the vocabulary
    # it is given (the vocabularies of the two checkpoints are identical, the templates not)
    tf = os.environ.get("CHAT_TEMPLATE_FILE")
    src = open(tf).read() if tf else gguf_str(vol, "tokenizer.chat_template")
    tpl = env.from_string(src)
    fails = 0
    for name, body in CASES.items():
        kw = {k: v for k, v in body.items() if k != "messages"}
        want = tpl.render(messages=body["messages"], add_generation_prompt=True, **kw)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(body, f)
            path = f.name
        try:
            p = subprocess.run([dump, vol, path], capture_output=True)
        finally:
            os.unlink(path)
        got = p.stdout.decode("utf-8", "replace")
        if p.returncode or got != want:
            fails += 1
            at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                      min(len(got), len(want)))
            print(f"FAIL {name}: rc={p.returncode} {p.stderr.decode().strip()}")
            print(f"  parts at byte {at}:\n  qe:       {got[max(0, at - 60):at + 60]!r}\n"
                  f"  template: {want[max(0, at - 60):at + 60]!r}")
        else:
            print(f"ok   {name} ({len(want)} bytes)")
    print("FAILS:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
