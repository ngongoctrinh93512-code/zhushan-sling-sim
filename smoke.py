"""Check a live local cockpit, including actual simulation frames."""
import json
from urllib.request import build_opener, ProxyHandler
from websockets.sync.client import connect


def main():
    http = build_opener(ProxyHandler({}))
    base = "http://127.0.0.1:18795"
    with http.open(base + "/api/health", timeout=10) as r:
        status = json.load(r)
    assert status["ok"] and status["n_sites"] == 24, status
    for scene in ["A0009_S0026", "DIKOU_XIELONGGANG"]:
        with connect("ws://127.0.0.1:18795/ws/sim", proxy=None, close_timeout=2) as ws:
            ws.send(json.dumps(dict(cmd="start", site_id=scene, airframe="T100S",
                                    control_mode="manual", wind_ms=3, payload_kg=85, anti_swing=True)))
            frames = []
            for _ in range(20):
                data = json.loads(ws.recv(timeout=15))
                if data.get("state") == "error":
                    raise RuntimeError(data["message"])
                if data["type"] == "frame":
                    frames.append(data["t"])
                    if len(frames) == 3:
                        break
            assert len(frames) == 3 and frames[-1] > frames[0], frames
            print(scene, frames)

if __name__ == "__main__":
    main()
