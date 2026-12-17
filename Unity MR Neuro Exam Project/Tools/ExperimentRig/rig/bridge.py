"""Client for the headset ExperimentBridge (SPEC section 3): newline-delimited JSON over TCP."""
import json
import socket
import time

from .common import BRIDGE_PORT


class BridgeError(RuntimeError):
    pass


class BridgeClient:
    def __init__(self, host="127.0.0.1", port=BRIDGE_PORT, timeout=10.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock = None
        self.buf = b""
        self.next_id = 1

    def connect(self, retries=1, delay=1.0):
        last = None
        for _ in range(max(1, retries)):
            try:
                self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.buf = b""
                return self
            except OSError as e:
                last = e
                time.sleep(delay)
        raise BridgeError(f"cannot connect to bridge {self.host}:{self.port}: {last}")

    def close(self):
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *a):
        self.close()

    def _readline(self, timeout):
        self.sock.settimeout(timeout)
        while b"\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise BridgeError("bridge closed the connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    on_reconnect = None     # optional hook, e.g. re-run `adb forward` (the adb server can restart mid-run)

    def call(self, cmd, timeout=None, **args):
        """Send one request, return the reply dict. Raises BridgeError on ok:false. A dropped
        connection (adb server restart) is re-established once, running on_reconnect first."""
        try:
            return self._call(cmd, timeout, **args)
        except (OSError, BridgeError) as e:
            if isinstance(e, BridgeError) and "closed" not in str(e) and "cannot connect" not in str(e):
                raise
            self.close()
            if self.on_reconnect:
                self.on_reconnect()
            self.connect(retries=5, delay=1.0)
            return self._call(cmd, timeout, **args)

    def _call(self, cmd, timeout=None, **args):
        if self.sock is None:
            self.connect()
        rid = self.next_id
        self.next_id += 1
        req = {"id": rid, "cmd": cmd}
        req.update(args)
        self.sock.sendall((json.dumps(req) + "\n").encode())
        while True:
            rep = json.loads(self._readline(timeout or self.timeout))
            if rep.get("id") == rid or "id" not in rep:
                break
        if not rep.get("ok", False):
            raise BridgeError(f"{cmd}: {rep.get('error', rep)}")
        return rep

    # --- typed helpers -----------------------------------------------------------------
    def ping(self):
        return self.call("ping")

    def status(self):
        return self.call("status")

    def mark(self, label):
        return self.call("mark", label=label)

    def set_condition(self, index=None, label=None):
        return self.call("set_condition", **({"index": index} if label is None else {"label": label}))

    def set_tracked_crop(self, on):
        return self.call("set_tracked_crop", on=bool(on))

    def get(self, target):
        return self.call("get", target=target)

    def set(self, target, value):
        return self.call("set", target=target, value=value)

    def vision(self, on=None):
        return self.call("vision", **({} if on is None else {"on": bool(on)}))

    def luma(self, on):
        return self.call("luma", on=bool(on))

    def snapshot(self, max_width=640):
        return self.call("snapshot", max_width=max_width, timeout=30)

    def dump(self, every_n, max_width=640):
        return self.call("dump", every_n=every_n, max_width=max_width)

    def flush(self):
        return self.call("flush")

    def commands(self):
        return self.call("commands")

    def quit(self):
        try:
            return self.call("quit")
        except BridgeError:
            return {}

    def wait_status(self, timeout=60.0):
        """Wait until the app answers status (app start-up can take a while)."""
        t_end = time.time() + timeout
        last = None
        while time.time() < t_end:
            try:
                if self.sock is None:
                    self.connect()
                return self._call("status")
            except (BridgeError, OSError) as e:
                last = e
                self.close()
                if self.on_reconnect:
                    try:
                        self.on_reconnect()
                    except Exception:
                        pass
                time.sleep(1.0)
        raise BridgeError(f"bridge did not answer status within {timeout}s: {last}")


def parse_override(text):
    """'Type.member=value' -> (target, python value) with JSON-scalar parsing."""
    target, sep, raw = text.partition("=")
    if not target or not sep:
        raise ValueError(f"bad --set '{text}', expected Type.member=value")
    try:
        val = json.loads(raw)
    except ValueError:
        val = raw
    return target.strip(), val
