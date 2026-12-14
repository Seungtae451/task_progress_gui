"""Self test (no GPU, no model, no network): builds tiny fake LeRobot datasets (v2.1 and v3) in a temp folder and checks
labels, progress/success targets, frame sampling, prompt/answer parsing, metrics, the HTTP API (incl. the Host check)
and the prediction + training workers end to end with a fake model. Last line: "selftest ok"."""
from __future__ import annotations

import json
import random
import shutil
import tempfile
import threading
import time
import urllib.request
from fractions import Fraction
from pathlib import Path

import core

FPS = 15
H, W = 96, 128
CAMS = ["observation.images.top", "observation.images.left_wrist"]
LENGTHS = [30, 24, 36, 27, 33, 21]


def marker(k):
    return 20 + (k * 5) % 220


def make_frame(k, cam):
    import numpy as np
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 1] = 60 + 40 * cam
    img[8:40, 8:40] = marker(k)
    return img


def frame_id(image, lo, hi):
    """Which frame index in [lo, hi) this decoded image is (markers are unique within one episode)."""
    import numpy as np
    a = np.asarray(image.convert("L"), dtype=float)
    sy, sx = a.shape[0] / H, a.shape[1] / W
    m = a[int(16 * sy):int(32 * sy), int(16 * sx):int(32 * sx)].mean()
    return lo + int(np.argmin([abs(marker(k) - m) for k in range(lo, hi)]))


def write_mp4(path, frames):
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = {"g": "4", "crf": "8"}
        for i, f in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(f, format="rgb24")
            vf.pts, vf.time_base = i, Fraction(1, FPS)
            for p in s.encode(vf):
                c.mux(p)
        for p in s.encode(None):
            c.mux(p)


def features():
    f = {c: {"dtype": "video", "shape": [H, W, 3], "names": ["height", "width", "channels"],
             "info": {"video.fps": FPS, "video.codec": "h264"}} for c in CAMS}
    f["observation.state"] = {"dtype": "float32", "shape": [2]}
    f["next.success"] = {"dtype": "bool", "shape": [1]}
    return f


def data_table(eps):
    import pyarrow as pa
    rows = {"episode_index": [], "frame_index": [], "timestamp": [], "next.success": []}
    for ep in eps:
        n = LENGTHS[ep]
        for i in range(n):
            rows["episode_index"].append(ep)
            rows["frame_index"].append(i)
            rows["timestamp"].append(i / FPS)
            rows["next.success"].append(ep % 3 != 2 and i == n - 1)  # episodes 2 and 5 fail
    return pa.table(rows)


def make_v21(root):
    import pyarrow.parquet as pq
    info = {"codebase_version": "v2.1", "fps": FPS, "features": features(), "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text("\n".join(
        json.dumps({"episode_index": e, "length": n, "tasks": ["put the cube in the bowl"]}) for e, n in enumerate(LENGTHS)))
    for ep, n in enumerate(LENGTHS):
        (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(data_table([ep]), root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        for ci, c in enumerate(CAMS):
            write_mp4(root / "videos" / "chunk-000" / c / f"episode_{ep:06d}.mp4", [make_frame(k, ci) for k in range(n)])
    # subtask labels from subtask_labeling_gui for episode 0 (approved) and 1 (draft: must be ignored)
    segs = [{"label": "reach", "start": 0.0, "end": 0.5}, {"label": "grasp", "start": 0.5, "end": 1.5},
            {"label": "place", "start": 1.5, "end": 2.0}]
    (root / "meta" / "subtask_annotations.json").write_text(json.dumps({"episodes": {
        "0": {"segments": segs, "approved": True}, "1": {"segments": segs, "approved": False}}}))


def make_v3(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    info = {"codebase_version": "v3.0", "fps": FPS, "features": features(),
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    rows, start = [], 0
    for ep, n in enumerate(LENGTHS):
        row = {"episode_index": ep, "length": n, "tasks": ["fold the towel"], "data/chunk_index": 0, "data/file_index": 0}
        for c in CAMS:
            row.update({f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": 0,
                        f"videos/{c}/from_timestamp": start / FPS, f"videos/{c}/to_timestamp": (start + n) / FPS})
        rows.append(row)
        start += n
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(data_table(range(len(LENGTHS))), root / "data" / "chunk-000" / "file-000.parquet")
    for ci, c in enumerate(CAMS):
        write_mp4(root / "videos" / c / "chunk-000" / "file-000.mp4",
                  [make_frame(k, ci) for k in range(sum(LENGTHS))])


def check_targets():
    tgt = {"duration": 10.0, "success": True, "final": 100.0, "segments": None}
    assert core.progress_at(0, tgt) == 0 and core.progress_at(5, tgt) == 50 and core.progress_at(10, tgt) == 100
    assert core.progress_at(99, tgt) == 100 and core.progress_at(-1, tgt) == 0
    assert core.success_at(9.0, tgt) is False and core.success_at(9.6, tgt) is True
    fail = {"duration": 10.0, "success": False, "final": 60.0, "segments": None}
    assert core.progress_at(10, fail) == 60 and core.progress_at(5, fail) == 30 and core.success_at(10, fail) is False
    segs = [{"label": "a", "start": 0, "end": 2}, {"label": "b", "start": 2, "end": 8}, {"label": "c", "start": 8, "end": 10}]
    st = {"duration": 10.0, "success": True, "final": 100.0, "segments": segs}
    assert core.progress_at(1, st) == round(100 * 0.5 / 3, 2), core.progress_at(1, st)
    assert core.progress_at(2, st) == round(100 / 3, 2) and core.progress_at(5, st) == 50.0
    assert core.progress_at(10, st) == 100.0
    assert core.progress_at(5, {"duration": 10.0, "success": None, "final": None, "segments": None}) is None
    t = core.frame_times(10.0, 5, None, 10)
    assert t[0] == 0 and t[-1] == 9.9 and len(t) == 5 and t == sorted(t)
    t = core.frame_times(10.0, 4, 6.0, 10)
    assert t[-1] == 5.9 and len(t) == 4
    rng = random.Random(0)
    wins = core.training_windows(st, 6, 8, rng, 10)
    assert len(wins) == 8 and wins[0]["times"][-1] == 9.9 and wins[0]["success"] is True
    assert all(len(w["progress"]) == 6 and w["progress"] == sorted(w["progress"]) for w in wins)
    assert any(w["times"][-1] < 9 and w["success"] is False for w in wins)


def check_parse():
    p, s = core.parse_answer('```json\n{"progress":[0,10,55,100],"success":true}\n```', 4)
    assert p == [0, 10, 55, 100] and s is True
    p, s = core.parse_answer('<think>hmm 99</think>{"progress": [0.1, 0.5], "success": "false"}', 3)
    assert [round(x) for x in p] == [10, 30, 50] and s is False, p
    p, s = core.parse_answer('{"progress":[0,20,40,60,80,100,120],"success":false}', 4)
    assert p[0] == 0 and p[-1] == 100 and len(p) == 4
    p, s = core.parse_answer('Progress: 70', 3)
    assert p == [70, 70, 70] and s is None
    p, s = core.parse_answer('{"progress":[0, 30, 60,', 3)  # truncated reply
    assert p[-1] == 60
    try:
        core.parse_answer("I cannot tell.", 3)
        raise AssertionError("no number must fail")
    except ValueError:
        pass
    msgs = core.messages("pick", [(0.0, "img0"), (1.5, "img1")], ["reach", "grasp"], core.answer_json([0, 50.4], False))
    assert msgs[0]["content"][0]["text"].count("exactly 2 progress") == 1 and "1. reach; 2. grasp" in msgs[0]["content"][0]["text"]
    assert [c["type"] for c in msgs[0]["content"]] == ["text", "text", "image", "text", "image"]
    assert json.loads(msgs[1]["content"][0]["text"]) == {"progress": [0, 50], "success": False}


def check_metrics():
    tgt = {"duration": 10.0, "success": True, "final": 100.0, "segments": None}
    pred = {"times": [0, 5, 9.9], "progress": [10, 50, 90], "success": True}
    m = core.episode_metrics(pred, tgt)
    assert abs(m["mae"] - (10 + 0 + 9) / 3) < 1e-6 and m["voc"] == 1.0 and m["success_ok"] is True, m
    m2 = core.episode_metrics({"times": [0, 5, 9.9], "progress": [90, 50, 10], "success": False}, tgt)
    assert m2["voc"] == -1.0 and m2["success_ok"] is False
    s = core.summarize([m, m2])
    assert s["success_acc"] == 0.5 and s["success_recall"] == 0.5 and s["episodes"] == 2
    assert core.spearman([1, 2, 3], [5, 5, 5]) is None


def check_dataset(root, v3):
    ds = core.Dataset(root)
    assert ds.cams == CAMS and ds.default_cam == CAMS[0] and ds.v3 == v3 and ds.success_key == "next.success"
    assert sorted(ds.episodes) == list(range(len(LENGTHS)))
    assert abs(ds.duration(2) - LENGTHS[2] / FPS) < 1e-9
    total = sum(LENGTHS)
    for ep in (2, 0, 4):
        path, off, dur = ds.video(ep, CAMS[0])
        times = core.frame_times(dur, 5, None, FPS)
        frames = core.sample_frames(path, off, dur, times, side=64)
        base = sum(LENGTHS[:ep]) if v3 else 0
        got = [frame_id(im, base, base + LENGTHS[ep]) - base for _, im in frames]
        want = [round(t * FPS) for t in times]
        assert all(abs(a - b) <= 1 for a, b in zip(got, want)), (ep, got, want)
        assert max(frames[0][1].size) <= 64
    found = ds.success_from_data()
    assert found == {e: e % 3 != 2 for e in range(len(LENGTHS))}, found
    if not v3:
        subs = ds.subtasks()
        assert list(subs) == [0] and [s["label"] for s in subs[0]] == ["reach", "grasp", "place"], subs
    # labels + split
    ds.set_label(1, success=False, final_progress=40)
    ds.set_label(3, success=True)
    assert ds.target(3)["final"] == 100.0 and ds.target(1)["final"] == 40.0 and ds.target(5) is None
    ds.set_label(3, success=None)
    assert ds.target(3) is None and "3" not in ds.labels["episodes"]
    ds2 = core.Dataset(root)
    assert ds2.label(1) == {"success": False, "final_progress": 40.0}
    splits = [ds2.split(e) for e in sorted(ds2.episodes)]
    assert splits == [core.Dataset(root).split(e) for e in sorted(ds2.episodes)]
    try:
        ds.set_label(1, final_progress=140)
        raise AssertionError("final progress > 100 must fail")
    except ValueError:
        pass
    return ds


def check_vlm_helpers():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "workers"))
    import vlm

    class Tok:
        eos_token = "<eos>"

    class P:
        tokenizer = Tok()
        chat_template = "{% if enable_thinking is defined %}{% endif %}"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
            text = "".join(f"<{m['role']}>{m['content'][0]['text']}<end>" for m in msgs)
            return text + ("<assistant>" if add_generation_prompt else "")
    p = P()
    assert vlm.template_kwargs(p) == {"enable_thinking": False}
    prompt = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
    full = prompt + [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}]
    assert vlm.answer_suffix(p, prompt, full) == "A<end>"
    p.chat_template = "plain"
    assert vlm.template_kwargs(p) == {}
    p.apply_chat_template = lambda msgs, **kw: "P<gen>" if kw.get("add_generation_prompt") else "other"
    assert vlm.answer_suffix(p, prompt, full) == "A<eos>"


def wait_job(port, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        info = get(port, f"/api/job?id={jid}")
        if info["state"] in ("done", "failed", "stopped"):
            return info
        time.sleep(0.3)
    raise AssertionError(f"job {jid} did not finish: {info}")


def get(port, path, host="127.0.0.1"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Host": f"{host}:{port}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def post(port, path, data):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"status": e.code, **json.loads(e.read() or b"{}")}


def check_http(root, tmp):
    import app
    from http.server import ThreadingHTTPServer
    app.APP.update(runs=tmp / "runs", demo=True, ds=None, models_dirs=[tmp / "models"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        try:
            get(port, "/api/state", host="evil.example")
            raise AssertionError("foreign Host must be refused")
        except urllib.error.HTTPError as e:
            assert e.code == 403
        assert "Task Progress" in urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        st = get(port, "/api/state")
        assert st["dataset"] is None and "fake (demo)" in st["models"]
        assert post(port, "/api/load", {"path": str(root)})["name"] == root.name
        assert post(port, "/api/import_success", {})["changed"] == len(LENGTHS)
        r = post(port, "/api/label", {"ep": 2, "final_progress": 55})
        assert r["label"] == {"success": False, "final_progress": 55.0}, r
        post(port, "/api/settings", {"task": "", "steps": "reach, grasp\nplace", "cam": CAMS[0]})
        assert get(port, "/api/state")["settings"]["steps"] == ["reach", "grasp", "place"]
        post(port, "/api/split", {"val_frac": 0.34, "seed": 1})
        ep = get(port, "/api/episode?ep=0")
        assert ep["truth"]["progress"][-1] == 100 and ep["cams"][CAMS[0]]["duration"] > 0
        body = urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}/video?ep=0&cam={CAMS[0]}", headers={"Range": "bytes=0-99"})).read()
        assert len(body) == 100
        # prediction job (fake model) through the real subprocess plumbing
        jid = post(port, "/api/predict", {"model": "fake (demo)", "episodes": "all", "frames": 6})["id"]
        info = wait_job(port, jid)
        assert info["state"] == "done", info["log"]
        ev = info["evaluation"]
        assert len(ev["rows"]) == len(LENGTHS) and ev["summary"]["all"]["voc"] == 1.0, ev
        assert ev["summary"]["all"]["mae"] is not None and ev["summary"]["all"]["success_n"] == len(LENGTHS)
        ep = get(port, "/api/episode?ep=1")
        assert ep["predictions"] and len(ep["predictions"][0]["progress"]) == 6
        jid = post(port, "/api/predict", {"model": "fake (demo)", "episodes": "this", "ep": 3, "mode": "online",
                                          "points": 4, "frames": 4})["id"]
        info = wait_job(port, jid)
        assert info["state"] == "done" and len(info["evaluation"]["rows"]) == 1
        # training job (fake model): metrics, adapter folder, listed for prediction
        jid = post(port, "/api/train", {"model": "fake (demo)", "name": "demo adapter", "epochs": 2, "windows": 3,
                                        "grad_accum": 2, "frames": 4})["id"]
        info = wait_job(port, jid)
        assert info["state"] == "done", info["log"]
        assert info["metrics"] and info["metrics"][-1]["step"] == info["total"] and "val_loss" in info["metrics"][-1]
        ads = get(port, "/api/state")["adapters"]
        assert ads and ads[0]["name"] == "demo_adapter" and ads[0]["frames"] == 4 and ads[0]["steps"] == ["reach", "grasp", "place"]
        r = post(port, "/api/train", {"model": "fake (demo)", "name": "demo adapter"})
        assert r.get("status") == 400 and "이미" in r["error"], r
        jid = post(port, "/api/predict", {"adapter": "demo_adapter", "model": "fake (demo)", "episodes": "val"})["id"]
        info = wait_job(port, jid)
        assert info["state"] == "done" and info["job"]["frames"] == 4 and info["job"]["adapter_name"] == "demo_adapter"
        # stop: a long fake training gets SIGINT and still saves its adapter
        jid = post(port, "/api/train", {"model": "fake (demo)", "name": "long", "epochs": 200, "windows": 20,
                                        "grad_accum": 1, "frames": 3})["id"]
        while get(port, f"/api/job?id={jid}")["done"] < 3:
            time.sleep(0.2)
        r = post(port, "/api/predict", {"model": "fake (demo)", "episodes": "all"})
        assert r.get("status") == 400, r  # one GPU job at a time
        post(port, "/api/stop", {"id": jid})
        info = wait_job(port, jid)
        assert info["state"] == "stopped", info
        assert core.read_json(tmp / "runs" / "adapters" / "long" / "train_config.json", {})["stopped"] is True
        assert post(port, "/api/delete_job", {"id": jid})["ok"]
        assert all(j["id"] != jid for j in get(port, "/api/jobs")["jobs"])
    finally:
        server.shutdown()


def run():
    tmp = Path(tempfile.mkdtemp(prefix="tpg_selftest_"))
    try:
        check_targets()
        check_parse()
        check_metrics()
        check_vlm_helpers()
        make_v21(tmp / "ds_v21")
        make_v3(tmp / "ds_v3")
        check_dataset(tmp / "ds_v21", False)
        check_dataset(tmp / "ds_v3", True)
        check_http(tmp / "ds_v21", tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest ok")


if __name__ == "__main__":
    run()
