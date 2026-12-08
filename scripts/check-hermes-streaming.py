"""Check native public streaming through the real private relay and bounded journal.

Run inside the Hermes image with this checkout mounted at /candidate. A scripted
loopback provider supplies split reasoning, interim text, a real read_file call,
and final text. The provider waits for the journal observer before finishing.
No model, external network, personal state or live service is used.
"""
import http.server
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading

signal.alarm(90)
sys.path.insert(0, "/candidate")
sys.path.insert(0, "/opt/hermes")
from assist.hermes_provider_relay import HermesProviderRelay
journal_spec = importlib.util.spec_from_file_location("run_stream_proof", "/candidate/manage/web/run_stream.py")
journal_module = importlib.util.module_from_spec(journal_spec)
sys.modules[journal_spec.name] = journal_module
journal_spec.loader.exec_module(journal_module)
RunStreamJournal = journal_module.RunStreamJournal

root = Path(tempfile.mkdtemp(prefix="hermes-stream-"))
os.environ["HERMES_HOME"] = str(root / "profile")
os.environ["TERMINAL_CWD"] = str(root)
(root / "note.txt").write_text("blue\n")
first = threading.Event()
release = threading.Event()
finished = threading.Event()
errors = []
requests = []
journal = RunStreamJournal()
assert journal.reserve("thread", "work") and journal.activate("thread", "work")


class Provider(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.send_json({"data": [{"id": "fixture", "context_length": 131072}]})

    def send_json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = request.get("messages", [])
        main = bool(request.get("tools")) and any(m.get("role") == "user" and m.get("content") == "Describe the note." for m in messages)
        has_tool = any(m.get("role") == "tool" for m in messages)
        if not main:
            answer = '{"title":"Read a note"}' if any("You name chat sessions." in str(m.get("content")) for m in messages) else "No changes are needed."
            self.send_json({"id": "side", "object": "chat.completion", "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]})
            return
        requests.append(request)
        assert request.get("stream"), "Native callback must select streaming"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def delta(value, finish=None):
            record = {"id": "main", "object": "chat.completion.chunk", "model": "fixture",
                      "choices": [{"index": 0, "delta": value, "finish_reason": finish}]}
            self.wfile.write(("data: " + json.dumps(record) + "\n\n").encode())
            self.wfile.flush()

        if not has_tool:
            delta({"role": "assistant", "reasoning_content": "PRIVATE-NATIVE-REASONING"})
            for text in ("<thi", "nk>PRIVATE-INLINE", "-REASONING</th", "ink>", "Checking the note."):
                delta({"content": text})
            assert release.wait(20), "Observer did not see text before provider completion"
            delta({"tool_calls": [{"index": 0, "id": "read-note", "type": "function",
                   "function": {"name": "read_file", "arguments": json.dumps({"path": str(root / "note.txt")})}}]}, "tool_calls")
        else:
            delta({"content": "The note "})
            delta({"content": "is blue."}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


provider = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=provider.serve_forever, daemon=True).start()


def observe(text):
    journal.publish_delta("thread", "work", text)
    if "Checking the note." in "".join(d["text"] for d in journal.read("thread", "work")["deltas"]):
        first.set()


relay = HermesProviderRelay(root, f"http://127.0.0.1:{provider.server_port}/v1", "fixture",
                           "fixture", 131072, lambda: True, on_text=observe)
relay.start()
spec = importlib.util.spec_from_file_location("worker", "/candidate/assist/hermes_runtime/worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker._CONTROL = str(relay.socket_path)
request_path = root / "request.json"
request_path.write_text(json.dumps({"session_id": "stream-proof", "model": "fixture",
    "toolsets": ["file"], "prompt": "Describe the note.", "work_id": "work"}))


def run():
    try:
        worker.main(str(request_path))
    except BaseException as error:
        errors.append(error)
    finally:
        finished.set()


thread = threading.Thread(target=run)
thread.start()
try:
    assert first.wait(30), ("No early public text", errors)
    early = journal.read("thread", "work")
    assert not finished.is_set() and relay.result is None
    assert "Checking the note." in "".join(d["text"] for d in early["deltas"])
    release.set()
    assert finished.wait(40), "Native turn did not finish"
    assert not errors, errors
    text = "".join(d["text"] for d in journal.read("thread", "work")["deltas"])
    assert "PRIVATE" not in text and "<think>" not in text, text
    assert "Checking the note." in text and "The note is blue." in text, text
    assert len(requests) == 2, "Real native tool round did not complete"
    tool_reply = next(m for m in requests[-1]["messages"]
                      if m.get("role") == "tool" and m.get("tool_call_id") == "read-note")
    tool_result = json.loads(tool_reply["content"])
    assert not tool_result.get("error") and "blue" in tool_result["content"], tool_result
    assert relay.result == {"failed": False, "reply": "The note is blue."}, relay.result
    print(json.dumps({"status": "PASS", "early_text": "".join(d["text"] for d in early["deltas"]),
        "streamed_text": text, "final": relay.result, "provider_calls": len(requests),
        "limits": "Real native worker, relay and journal; scripted provider. No Emacs UI, host queue or model acceptance."}))
finally:
    release.set()
    thread.join(3)
    relay.close()
    provider.shutdown()
    provider.server_close()
