"""Fixed container-local adapter for the pinned native Bot Desktop modules."""
from __future__ import annotations

import json
import re
import selectors
import socket
import sys


def main():
    # This script is copied beside the worker, outside the upstream source tree.
    sys.path.insert(0, "/opt/hermes")
    from tools.bot_desktop import lease, runtime
    from tools.bot_desktop.rfb_filter import RfbClientFilter

    raw = sys.stdin.buffer.readline(1025)
    if len(raw) > 1024 or not raw.endswith(b"\n"):
        raise ValueError("Invalid native display request")
    request = json.loads(raw)
    action = request.get("action")
    viewer = request.get("viewer", "")
    if action != "status" and not re.fullmatch(r"[A-Za-z0-9_-]{20,128}", viewer):
        raise ValueError("Invalid native viewer")
    if action == "status":
        result = {"running": runtime.status().running, "lease": lease.public_view(lease.get())}
    elif action == "acquire":
        if not runtime.status().running:
            raise RuntimeError("Native screen is unavailable")
        runtime.touch_activity()
        result = {"lease": lease.public_view(lease.acquire(viewer))}
    elif action == "release":
        result = {"lease": lease.public_view(lease.release(viewer, epoch=request["epoch"]))}
    elif action == "stream":
        epoch = request["epoch"]

        def may_input():
            current = lease.get()
            return (current.holder == lease.HUMAN and current.viewer_id == viewer
                    and current.epoch == epoch)

        stream_filter = RfbClientFilter(may_input)
        path = runtime.rfb_socket_path()
        if path is None or not may_input():
            raise RuntimeError("Native viewer no longer owns the screen")
        with socket.socket(socket.AF_UNIX) as remote, selectors.DefaultSelector() as ready:
            remote.settimeout(5)
            remote.connect(str(path))
            remote.settimeout(None)
            ready.register(remote, selectors.EVENT_READ)
            ready.register(sys.stdin.buffer, selectors.EVENT_READ)
            while True:
                for key, _events in ready.select(timeout=30):
                    if key.fileobj is remote:
                        data = remote.recv(65536)
                        if not data:
                            return
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()
                    else:
                        data = sys.stdin.buffer.read1(65536)
                        if not data:
                            return
                        permitted = stream_filter.feed(data)
                        if permitted:
                            remote.sendall(permitted)
                    runtime.touch_activity()
                # A lost holder cannot retain an interactive attachment.
                if not may_input():
                    return
        return
    else:
        raise ValueError("Unsupported native display action")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
