"""Host-owned attachment to an exact native Hermes desktop generation."""
from __future__ import annotations

from dataclasses import dataclass, field
import hmac
import json
from pathlib import Path
import secrets
import socket
import time


class NativeDisplayUnavailable(RuntimeError):
    pass


@dataclass
class HumanControl:
    viewer: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    epoch: int | None = None
    attachment: str | None = None
    attachment_at: float = 0
    stream: object = None
    held_runs: dict = field(default_factory=dict)


def native_command(turn, action, **values):
    """Use only the captured generation and fixed helper; no client path or shell."""
    container = turn.backend.container
    execution = container.client.api.exec_create(container.id,
        ["/opt/hermes/.venv/bin/python", "/opt/assist/hermes_display.py"],
        stdin=True, stdout=True, stderr=False)
    connection = container.client.api.exec_start(execution["Id"], socket=True)
    raw = connection._sock
    handed_off = False
    try:
        raw.settimeout(10)
        raw.sendall(json.dumps({"action": action, **values}).encode() + b"\n")
        if action == "stream":
            raw.settimeout(None)
            stream = NativeStream(container, execution["Id"], connection)
            handed_off = True
            return stream
        raw.shutdown(socket.SHUT_WR)
        from docker.utils.socket import frames_iter
        output = bytearray()
        for _channel, chunk in frames_iter(raw, tty=False):
            output.extend(chunk)
            if len(output) > 4096:
                raise NativeDisplayUnavailable("Native display response exceeds its bound")
        if container.client.api.exec_inspect(execution["Id"])["ExitCode"] != 0:
            raise NativeDisplayUnavailable("Native browser screen is unavailable")
        return json.loads(output)
    finally:
        if not handed_off:
            connection._response.close()
            connection.close()


class NativeStream:
    """One attached exec; closing input must prove that exact helper exited."""

    def __init__(self, container, execution, connection):
        from docker.utils.socket import frames_iter
        self.container, self.execution, self.connection = container, execution, connection
        self.socket = connection._sock
        self.input_closed = False
        self.closed = False
        self.frames = frames_iter(connection._sock, tty=False)

    def read(self):
        try:
            frame = next(self.frames, None)
        except OSError:
            if self.input_closed:
                return b""
            raise
        return frame[1] if frame is not None else b""

    def write(self, data):
        self.socket.sendall(data)

    def close(self):
        if self.closed:
            return
        if not self.input_closed:
            self.input_closed = True
            try:
                self.socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.connection._response.close()
            self.connection.close()
        deadline = time.monotonic() + 2
        while self.container.client.api.exec_inspect(self.execution)["Running"]:
            if time.monotonic() >= deadline:
                raise NativeDisplayUnavailable("Native viewer cleanup is not confirmed")
            time.sleep(0.01)
        self.closed = True


def offer(runtime, tid):
    turn = runtime.turns.get(tid)
    if turn is None or turn.backend is None:
        return None
    with runtime.lock:
        turn = runtime.turns.get(tid)
        if (turn is None or turn.backend is None or turn.finished.is_set()
                or turn.relay.stopped or turn.relay.result is not None or not turn.screen_path
                or not Path(turn.screen_path).is_socket()):
            return None
        return {"generation": turn.backend.container.id, "kind": "hermes-rfb"}


def control(runtime, tid, action, generation, viewer=None):
    with runtime.lock:
        turn = runtime.turns.get(tid)
        if (turn is None or turn.backend is None or turn.backend.container.id != generation
                or turn.finished.is_set() or turn.relay.stopped or turn.relay.result is not None):
            raise NativeDisplayUnavailable("This native browser generation is no longer available")
        if (action == "return" and turn.human is None and viewer is not None
                and turn.returned_viewer is not None
                and hmac.compare_digest(viewer, turn.returned_viewer)):
            return {"state": "returned", "waiting": []}
        if action == "takeover" and viewer is None:
            waiting = turn.human.held_runs if turn.human is not None else {}
            if turn.human and turn.human.stream:
                turn.human.stream.close()
            turn.relay.request_pause(human=True)
            turn.human = HumanControl(held_runs=waiting)
            turn.returned_viewer = None
            # Give the client its owner token before fallible acquisition, so
            # an acquisition failure does not lose its Return identity.
            return {"state": "pending", "viewer": turn.human.viewer, "attachment": None}
        human = turn.human
        if (human is None or viewer is None and action != "takeover"
                or viewer is not None and not hmac.compare_digest(viewer, human.viewer)):
            raise NativeDisplayUnavailable("This viewer no longer owns browser control")
        if action == "return":
            if human.stream is not None:
                human.stream.close()
                human.stream = None
            # An acquire may commit even when its acknowledgment was lost.
            result = native_command(turn, "release", viewer=human.viewer, epoch=human.epoch)
            if result["lease"]["holder"] != "agent":
                raise NativeDisplayUnavailable("Another viewer controls this browser")
            waiting = list(human.held_runs)
            with turn.relay.condition:
                turn.relay.handoff_epoch = turn.relay.human_epoch
            turn.returned_viewer = human.viewer
            turn.human = None
            return {"state": "returned", "waiting": waiting}
        if action not in {"takeover", "status"}:
            raise NativeDisplayUnavailable("Unsupported native browser action")
        if human.epoch is None and turn.paused and turn.relay.parked:
            result = native_command(turn, "acquire", viewer=human.viewer)
            human.epoch = result["lease"]["epoch"]
        if (human.epoch is not None and human.stream is None
                and (human.attachment is None or time.monotonic() - human.attachment_at >= 30)):
            human.attachment = secrets.token_urlsafe(32)
            human.attachment_at = time.monotonic()
        return {"state": "human" if human.epoch is not None else "pending",
                "viewer": human.viewer, "attachment": human.attachment}


def attach(runtime, tid, token):
    with runtime.lock:
        turn = runtime.turns.get(tid)
        human = turn.human if turn else None
        if (turn is None or turn.relay.stopped or human is None
                or human.epoch is None or human.attachment is None
                or time.monotonic() - human.attachment_at >= 30
                or not hmac.compare_digest(token, human.attachment)):
            raise NativeDisplayUnavailable("Browser attachment is no longer available")
        human.attachment = None
        human.stream = native_command(turn, "stream", viewer=human.viewer, epoch=human.epoch)
        return human.stream


def detach(runtime, tid, stream):
    with runtime.lock:
        stream.close()
        turn = runtime.turns.get(tid)
        if turn and turn.human and turn.human.stream is stream:
            turn.human.stream = None


def defer(runtime, run):
    turn = runtime.turns.get(run.thread_id)
    if turn is None or turn.human is None:
        return False
    with runtime.lock:
        turn = runtime.turns.get(run.thread_id)
        if turn is None or turn.human is None:
            return False
        turn.human.held_runs[(run.id, run.thread_id)] = None
        return True


def stop_waiting_work(runtime, run):
    """Stop exact timed-out work, or return None while a human owns it.

    The caller restores its claimed Run to pending before registering its wake.
    Other stop_work callers retain unconditional cancellation and hard stops.
    """
    with runtime.lock:
        turn = runtime.turns.get(run.thread_id)
        if turn is not None and turn.work_id == run.work_id and turn.human is not None:
            return None
        return runtime.stop_work(run.thread_id, run.work_id)
