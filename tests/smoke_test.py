"""サーバー全体の通し確認（GPU不要）。  python tests/smoke_test.py"""
import io
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_engine import FakeEngine  # noqa: E402
from easy_server import create_app  # noqa: E402


def main():
    app = create_app(FakeEngine(), repo_dir=ROOT / "Irodori-TTS", token="secret")
    c = app.test_client()
    assert c.get("/api/config").status_code == 401
    assert c.get("/?key=secret").status_code == 302
    cfg = c.get("/api/config").get_json()
    assert cfg["defaults"]["checkpoint"] and cfg["models"]
    r = c.post("/api/generate", json=dict(mode="design", values=dict(text="こんにちは", num_candidates=3, seed_raw="5"), speed=1))
    assert r.status_code == 200, r.get_json()
    jid = r.get_json()["job"]["id"]
    for _ in range(200):
        job = c.get(f"/api/jobs/{jid}").get_json()["job"]
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert [i["seed"] for i in job["items"]] == [5, 6, 7], job["items"]
    a = c.get(job["items"][0]["url"])
    assert a.status_code == 200 and a.data[:4] == b"RIFF"
    part = c.get(job["items"][0]["url"], headers={"Range": "bytes=0-99"})
    assert part.status_code == 206
    z = c.get(f"/api/jobs/{jid}/zip?items=1,3")
    names = zipfile.ZipFile(io.BytesIO(z.data)).namelist()
    assert len(names) == 3 and names[-1] == "生成情報.txt", names
    r = c.post("/api/generate", json=dict(mode="design", values=dict(text="", num_candidates=1)))
    assert r.status_code == 400 and "空欄" in r.get_json()["error"]
    r = c.post("/api/generate", json=dict(mode="clone", values=dict(text="x")))
    assert r.status_code == 400
    print("smoke test OK:", job["timings"])


if __name__ == "__main__":
    main()
