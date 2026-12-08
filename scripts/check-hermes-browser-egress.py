"""Check native Chromium HTTP/HTTPS resources through the actual egress proxy.

Uses an internal Docker network and a self-signed fixture TLS server. The
certificate exception exists only in the temporary browser profile. No host
ports, external services or inference are used. Bound the invocation with timeout.
"""
import argparse
import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
import uuid

import docker


SERVER_SCRIPT = r'''import http.server
import ssl
import threading

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path.startswith("/app.js"):
            body, kind = b"window.fixtureScript=true", "application/javascript"
        elif self.path.startswith("/style.css"):
            body, kind = b"body{color:rgb(12,34,56)}", "text/css"
        else:
            body = ("<html><head>" + "".join(
                f'<link rel="stylesheet" href="/style.css?i={i}">'
                f'<script src="/app.js?i={i}"></script>' for i in range(8))
                + "</head><body>fixture</body></html>").encode()
            kind = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

plain = http.server.ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
tls = http.server.ThreadingHTTPServer(("0.0.0.0", 8443), Handler)
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain("/fixture/cert.pem", "/fixture/key.pem")
tls.socket = context.wrap_socket(tls.socket, server_side=True)
threading.Thread(target=plain.serve_forever, daemon=True).start()
tls.serve_forever()
'''

BROWSER_SCRIPT = r'''import os
import json
from pathlib import Path

os.environ["HERMES_HOME"] = "/tmp/browser-profile"
profile = Path(os.environ["HERMES_HOME"])
profile.mkdir(exist_ok=True)
profile.joinpath("config.yaml").write_text(json.dumps({"browser": {
    "cloud_provider": "local", "chromium_args": [
        "--proxy-server=" + os.environ["HTTP_PROXY"], "--proxy-bypass-list=<-loopback>",
        "--ignore-certificate-errors"]}}))
from tools.browser_use_cli import browser_exec

expression = """({url:location.href,script:window.fixtureScript===true,
color:getComputedStyle(document.body).color,
resources:performance.getEntriesByType('resource').map(x=>({name:x.name,status:x.responseStatus}))})"""
for url in ("http://http.fixture.test:8080/", "https://https.fixture.test:8443/"):
    code = f"new_tab({url!r})\nwait_for_load()\nprint(js({expression!r}))"
    print(json.dumps({"url": url, "result": browser_exec(code, timeout_s=30)}), flush=True)
print(json.dumps({"denied": browser_exec(
    "new_tab('http://denied.fixture.test/')\nwait_for_load()\nprint(js('document.body.textContent'))",
    timeout_s=20)}), flush=True)
'''

ORDINARY_SCRIPT = r'''import importlib.util
import json
import os
from pathlib import Path
os.environ.update(BROWSER_RUNTIME_DIR="/tmp/ordinary-browser", BROWSER_PROXY_HOST=os.environ["PROXY_NAME"],
                  BROWSER_PROXY_PORT="8889", TMPDIR="/tmp")
Path(os.environ["BROWSER_RUNTIME_DIR"]).mkdir()
spec = importlib.util.spec_from_file_location("runner", "/fixture/runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
worker = runner.BrowserWorker()
try:
    worker.start_engine()
    observed = worker.open("http://http.fixture.test:8080/")
    page = worker.pages[observed["page_id"]]
    page.wait_for_load_state("load")
    state = page.evaluate("({script:window.fixtureScript===true,color:getComputedStyle(document.body).color,resources:performance.getEntriesByType('resource').map(x=>({name:x.name,status:x.responseStatus}))})")
    print(json.dumps(state), flush=True)
    assert state["script"] and state["color"] == "rgb(12, 34, 56)", state
    resources = {item["name"].rsplit("/", 1)[-1]: item["status"] for item in state["resources"]}
    assert all(resources.get(f"{name}?i={i}") == 200 for name in ("app.js", "style.css") for i in range(8)), state
finally:
    worker.revoke()
'''

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--proxy-image", required=True)
parser.add_argument("--runtime-image", required=True)
parser.add_argument("--harness", choices=["hermes", "ordinary"], default="hermes")
args = parser.parse_args()
signal.signal(signal.SIGTERM, lambda *_args: sys.exit(124))
client = docker.from_env(timeout=15)
containers = []
network = None
try:
    with tempfile.TemporaryDirectory(prefix="native-browser-egress-") as temporary:
        directory = Path(temporary)
        directory.chmod(0o755)
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(directory / "key.pem"), "-out", str(directory / "cert.pem"),
            "-days", "1", "-subj", "/CN=https.fixture.test"],
            check=True, capture_output=True, timeout=15)
        network = client.networks.create("native-browser-check-" + uuid.uuid4().hex[:12], internal=True)
        network.reload()

        def start(image, **kwargs):
            container = client.containers.run(image, detach=True, network=network.name, **kwargs)
            containers.append(container)
            container.reload()
            return container

        fixture_mount = {str(directory): {"bind": "/fixture", "mode": "ro"}}
        (directory / "server.py").write_text(SERVER_SCRIPT)
        server = start(args.proxy_image, entrypoint="python3", command=["-u", "/fixture/server.py"],
                       user=f"{os.getuid()}:{os.getgid()}",
                       volumes=fixture_mount)
        server_ip = server.attrs["NetworkSettings"]["Networks"][network.name]["IPAddress"]
        proxy = start(args.proxy_image, environment={
            "EGRESS_ALLOWLIST": "http.fixture.test,https.fixture.test",
            "EGRESS_SANDBOX_CIDR": network.attrs["IPAM"]["Config"][0]["Subnet"]},
            extra_hosts={"http.fixture.test": server_ip, "https.fixture.test": server_ip},
            volumes={str(directory): {"bind": "/client-map", "mode": "ro"}})
        (directory / "browser.py").write_text(BROWSER_SCRIPT)
        (directory / "ordinary.py").write_text(ORDINARY_SCRIPT)
        (directory / "runner.py").write_text((Path(__file__).parents[1] / "assist/browser/runner.py").read_text())
        box = start(args.runtime_image, entrypoint="sleep", command=["120"], init=True,
                    security_opt=["seccomp=" + (Path(__file__).parents[1] / "dockerfiles/browser-seccomp.json").read_text()],
                    environment={"HTTP_PROXY": f"http://{proxy.name}:8888",
                                 "HTTPS_PROXY": f"http://{proxy.name}:8888",
                                 "PROXY_NAME": proxy.name,
                                 "NO_PROXY": "localhost,127.0.0.1"}, volumes=fixture_mount)
        box_ip = box.attrs["NetworkSettings"]["Networks"][network.name]["IPAddress"]
        mapping = directory / "client-map.json"
        mapping.write_text(json.dumps({box_ip: {
            "thread_id": "fixture", "generation": box.id,
            "kind": "hermes" if args.harness == "hermes" else "sandbox",
            **({"browser_armed": True} if args.harness == "ordinary" else {})}}))
        mapping.chmod(0o644)
        if args.harness == "ordinary":
            result = box.exec_run(["/opt/assist-browser/bin/python", "/fixture/ordinary.py"])
            assert result.exit_code == 0, result.output.decode(errors="replace")
            print(result.output.decode(), flush=True)
            print(json.dumps({"status": "PASS", "harness": "ordinary", "proxy_image": proxy.image.id}), flush=True)
            sys.exit(0)
        result = box.exec_run(["/opt/hermes/.venv/bin/python", "/fixture/browser.py"])
        assert result.exit_code == 0, result.output.decode(errors="replace")
        outcomes = [json.loads(line) for line in result.output.decode().splitlines() if line.startswith("{")]
        pages = [row for row in outcomes if "url" in row]
        assert len(pages) == 2, outcomes
        for row in pages:
            response = json.loads(row["result"])
            assert response["success"], response
            page = ast.literal_eval(response["output"].strip())
            assert page["url"] == row["url"] and page["script"] is True, page
            assert page["color"] == "rgb(12, 34, 56)", page
            resources = {item["name"].rsplit("/", 1)[-1]: item["status"] for item in page["resources"]}
            expected = {f"{name}?i={i}" for name in ("app.js", "style.css") for i in range(8)}
            assert all(resources.get(name) == 200 for name in expected), page
        denied = [row for row in outcomes if "denied" in row]
        assert len(denied) == 1 and "403" in denied[0]["denied"], outcomes
        proxy_log = proxy.logs().decode()
        assert "THROTTLE" not in proxy_log, proxy_log
        print(json.dumps({"status": "PASS", "proxy_image": proxy.image.id,
                          "runtime_image": box.image.id, "pages": pages, "denied": 403,
                          "limits": "Private HTTP/1.1 fixture; no inference or live services."}, indent=2))
finally:
    for container in reversed(containers):
        container.remove(force=True)
    if network is not None:
        network.remove()
    client.close()
