"""Challenger regression test for concurrent /api/chat requests on auto/MPS device."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _pick_free_port() -> int:
    """Bind an ephemeral localhost port != 8765 and return its port number."""
    for _ in range(10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port != 8765:
            return port
    raise RuntimeError("Failed to allocate a non-8765 ephemeral port.")


class TestServerConcurrencyOnDefaultDevice(unittest.TestCase):
    """Regression test for MPS Metal command-buffer crash under concurrent requests."""

    def test_concurrent_chat_requests_on_auto_device_do_not_crash_server(self) -> None:
        port = _pick_free_port()
        proc = subprocess.Popen(
            [
                sys.executable,
                str(PROJECT_ROOT / "server.py"),
                "--port",
                str(port),
                "--device",
                "auto",
                "--allow-untrained",
            ],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.time() + 15.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/api/health",
                        timeout=1.0,
                    ) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.1)

            if not ready:
                out, err = proc.communicate(timeout=5)
                self.fail(
                    f"Server failed to become ready (rc={proc.returncode}):\n"
                    f"stdout={out}\nstderr={err}"
                )

            def send_chat(idx: int) -> tuple[int, dict]:
                payload = json.dumps(
                    {"message": f"ROMEO {idx}:\n", "max_new_tokens": 16}
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=20.0) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            errors: list[str] = []
            statuses: list[int] = []
            with ThreadPoolExecutor(max_workers=12) as pool:
                futures = [pool.submit(send_chat, i) for i in range(12)]
                for idx, fut in enumerate(futures):
                    try:
                        status, data = fut.result()
                        statuses.append(status)
                        self.assertEqual(data.get("generated_tokens"), 16)
                    except Exception as exc:
                        errors.append(f"worker {idx}: {exc!r}")

            if proc.poll() is not None or errors:
                proc.terminate()
                out, err = proc.communicate(timeout=5)
                self.fail(
                    f"Server crashed or dropped connections under concurrent requests "
                    f"(rc={proc.returncode}, errors={errors}):\nstderr:\n{err}"
                )

            self.assertEqual(statuses, [200] * 12)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
