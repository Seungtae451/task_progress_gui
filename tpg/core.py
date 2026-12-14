"""Shared logic for the Task Progress GUI: LeRobot dataset reading, progress/success targets, the prompt the
vision-language model sees, parsing its answer, and metrics. Used by the server (app.py) and by the GPU workers.

Only needs the standard library + pyarrow (episode tables, data parquet) + av (frame decoding) + Pillow (frames as
images for the model). Never touches the network.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import tempfile
from pathlib import Path

LABELS_FILE = "progress_labels.json"  # <dataset>/meta/progress_labels.json: this tool's only write into a dataset
SUBTASK_FILE = "subtask_annotations.json"  # written by subtask_labeling_gui
HIDDEN_CAMERA = re.compile(r"wrist|hand", re.I)  # default camera = first video key that is not a wrist/hand camera
SUCCESS_KEYS = ("next.success", "success", "is_success", "episode_success", "task_success")
SUCCESS_AT = 0.95  # a frame counts as "task completed" once a successful episode has reached 95 % progress
PROMPT_VERSION = 1  # stored with every adapter; bump when the prompt text changes


# ------------------------------------------------------------------------------------------------ small helpers
def write_json_atomic(path: Path, data, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    tmp.replace(path)


def read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------ dataset
class Dataset:
    """A local LeRobot dataset, v2.1 (one mp4 per episode) or v3 (episodes cut out of shared mp4 files).
    Read-only except for meta/progress_labels.json (this tool's labels), which is written atomically."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise ValueError(f"meta/info.json 이 없습니다: {self.root}")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self.fps = float(self.info.get("fps") or 30)
        features = self.info.get("features", {})
        self.cams = [k for k, v in features.items() if v.get("dtype") == "video"]
        if not self.cams:
            raise ValueError("데이터셋에 영상(video) 특성이 없습니다.")
        self.default_cam = next((c for c in self.cams if not HIDDEN_CAMERA.search(c)), self.cams[0])
        self.success_key = next((k for k in SUCCESS_KEYS if k in features), None)
        self.v3 = str(self.info.get("codebase_version", "")).startswith("v3")
        self.episodes = {int(row["episode_index"]): row for row in self._read_episodes()}
        if not self.episodes:
            raise ValueError("meta/ 에서 에피소드를 찾지 못했습니다.")
        self.labels_path = self.root / "meta" / LABELS_FILE
        self.labels = read_json(self.labels_path, {})
        self.labels.setdefault("version", 1)
        self.labels.setdefault("episodes", {})
        self.labels.setdefault("split", {"seed": 0, "val_frac": 0.2})
        self._subtasks = None

    # -- reading
    def _read_episodes(self):
        folder = self.root / "meta" / "episodes"
        files = sorted(folder.rglob("*.parquet")) if folder.is_dir() else []
        if files:
            import pyarrow.parquet as pq
            rows = []
            for f in files:
                names = [n for n in pq.read_schema(f).names
                         if n in ("episode_index", "length", "tasks", "data/chunk_index", "data/file_index")
                         or n.startswith("videos/")]
                rows += pq.read_table(f, columns=names).to_pylist()
            return rows
        jsonl = self.root / "meta" / "episodes.jsonl"
        if jsonl.is_file():
            return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        return []

    def video(self, ep, cam=None):
        """(mp4 path, offset seconds inside that file, duration seconds) of one episode on one camera."""
        cam = cam or self.default_cam
        if cam not in self.cams or ep not in self.episodes:
            raise KeyError(f"알 수 없는 에피소드/카메라: {ep} {cam}")
        row = self.episodes[ep]
        template = self.info["video_path"]
        if self.v3:
            ci, fi = row[f"videos/{cam}/chunk_index"], row[f"videos/{cam}/file_index"]
            start, end = row[f"videos/{cam}/from_timestamp"], row[f"videos/{cam}/to_timestamp"]
            path = self.root / template.format(video_key=cam, chunk_index=ci, file_index=fi)
            return path, float(start), float(end) - float(start)
        chunk = ep // int(self.info.get("chunks_size", 1000))
        path = self.root / template.format(video_key=cam, episode_chunk=chunk, episode_index=ep)
        return path, 0.0, float(row["length"]) / self.fps

    def duration(self, ep):
        return float(self.episodes[ep]["length"]) / self.fps

    def task(self, ep):
        tasks = self.episodes[ep].get("tasks") or []
        return str(tasks[0]) if len(tasks) else ""

    def data_file(self, ep):
        row, template = self.episodes[ep], self.info.get("data_path", "")
        if self.v3:
            rel = template.format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        else:
            rel = template.format(episode_chunk=ep // int(self.info.get("chunks_size", 1000)), episode_index=ep)
        return self.root / rel

    def subtasks(self):
        """{episode: [{"label", "start", "end"}]} from subtask_labeling_gui. Approved episodes in
        meta/subtask_annotations.json first; otherwise the official `language_persistent` subtask rows."""
        if self._subtasks is not None:
            return self._subtasks
        out = {}
        ann = read_json(self.root / "meta" / SUBTASK_FILE, {})
        for key, a in (ann.get("episodes") or {}).items():
            if a.get("approved") and a.get("segments") and int(key) in self.episodes:
                out[int(key)] = sorted(({"label": s["label"], "start": float(s["start"]), "end": float(s["end"])}
                                        for s in a["segments"]), key=lambda s: s["start"])
        if "language_persistent" in self.info.get("features", {}):
            out = {**self._official_subtasks(), **out}
        self._subtasks = out
        return out

    def _official_subtasks(self):
        import pyarrow.parquet as pq
        out, seen = {}, set()
        for ep in sorted(self.episodes):
            path = self.data_file(ep)
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if "language_persistent" not in pq.read_schema(path).names:
                continue
            t = pq.read_table(path, columns=["episode_index", "language_persistent"])
            first = {}
            for e, rows in zip(t.column("episode_index").to_pylist(), t.column("language_persistent").to_pylist()):
                first.setdefault(int(e), rows)
            for e, rows in first.items():
                starts = sorted((float(r["timestamp"]), r["content"]) for r in rows or [] if r.get("style") == "subtask")
                if starts and e in self.episodes:
                    dur = self.duration(e)
                    ends = [s for s, _ in starts[1:]] + [dur]
                    out[e] = [{"label": lab, "start": s, "end": max(s, en)} for (s, lab), en in zip(starts, ends)]
        return out

    def success_from_data(self):
        """{episode: bool} from a success column in data/*.parquet (value on the episode's last frame)."""
        if not self.success_key:
            return {}
        import pyarrow.parquet as pq
        out, seen = {}, set()
        for ep in sorted(self.episodes):
            path = self.data_file(ep)
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            t = pq.read_table(path, columns=["episode_index", self.success_key]).to_pylist()
            for row in t:
                v = row[self.success_key]
                if isinstance(v, list):
                    v = v[0] if v else None
                if v is not None:
                    out[int(row["episode_index"])] = bool(v)  # rows are in frame order: the last one wins
        return out

    # -- labels (meta/progress_labels.json)
    def label(self, ep):
        return self.labels["episodes"].get(str(ep), {})

    def set_label(self, ep, success=..., final_progress=..., note=...):
        if ep not in self.episodes:
            raise KeyError(f"알 수 없는 에피소드: {ep}")
        cur = dict(self.label(ep))
        if success is not ...:
            cur["success"] = None if success is None else bool(success)
        if final_progress is not ...:
            if final_progress in (None, ""):
                cur["final_progress"] = None
            else:
                fp = float(final_progress)
                if not 0 <= fp <= 100:
                    raise ValueError("최종 진행도는 0~100 사이여야 합니다.")
                cur["final_progress"] = fp
        if note is not ...:
            cur["note"] = str(note or "")[:500]
        cur = {k: v for k, v in cur.items() if v not in (None, "")}
        if cur:
            self.labels["episodes"][str(ep)] = cur
        else:
            self.labels["episodes"].pop(str(ep), None)
        self.save_labels()

    def set_split(self, val_frac=None, seed=None):
        sp = self.labels["split"]
        if val_frac is not None:
            if not 0 <= float(val_frac) < 1:
                raise ValueError("검증 비율은 0 이상 1 미만이어야 합니다.")
            sp["val_frac"] = float(val_frac)
        if seed is not None:
            sp["seed"] = int(seed)
        self.save_labels()

    def save_labels(self):
        write_json_atomic(self.labels_path, self.labels)

    def split(self, ep):
        """'val' or 'train': a stable per-episode hash, so adding episodes never moves old ones between splits."""
        sp = self.labels["split"]
        r = random.Random(f"{sp.get('seed', 0)}:{ep}").random()
        return "val" if r < float(sp.get("val_frac", 0.2)) else "train"

    def target(self, ep):
        """Everything the progress/success targets of one episode depend on, or None if it has no usable label."""
        lab = self.label(ep)
        success = lab.get("success")
        final = lab.get("final_progress")
        if final is None:
            final = 100.0 if success else None
        if final is None and success is None:
            return None
        return {"duration": self.duration(ep), "success": success, "final": final,
                "segments": self.subtasks().get(ep)}

    def summary(self):
        subs = self.subtasks()
        eps = []
        for i in sorted(self.episodes):
            lab = self.label(i)
            eps.append({"i": i, "dur": round(self.duration(i), 2), "task": self.task(i), "split": self.split(i),
                        "success": lab.get("success"), "final": lab.get("final_progress"),
                        "note": lab.get("note", ""), "subtasks": len(subs.get(i, []))})
        return {"name": self.root.name, "root": str(self.root), "fps": self.fps, "cams": self.cams,
                "default_cam": self.default_cam, "success_key": self.success_key, "episodes": eps,
                "split": self.labels["split"], "version": self.info.get("codebase_version", "")}


# ------------------------------------------------------------------------------------------------ targets
def progress_at(t, tgt):
    """Ground-truth progress in [0, 100] at time t (seconds from episode start).

    base: with subtask segments (K steps) = (finished steps + elapsed share of the current step) / K,
          otherwise elapsed time / duration.
    progress = base x final_progress (100 for a successful episode; set by hand for a failed one)."""
    if tgt is None or tgt.get("final") is None:
        return None
    dur = max(tgt["duration"], 1e-6)
    t = min(max(float(t), 0.0), dur)
    segs = tgt.get("segments")
    if segs:
        k = len(segs)
        idx = 0
        for i, s in enumerate(segs):
            if t >= s["start"]:
                idx = i
        s = segs[idx]
        span = max(s["end"] - s["start"], 1e-6)
        base = (idx + min(max((t - s["start"]) / span, 0.0), 1.0)) / k
    else:
        base = t / dur
    return round(100.0 * base * float(tgt["final"]) / 100.0, 2)


def success_at(t, tgt):
    """Task completed at time t? True only for successful episodes once they reach SUCCESS_AT of their progress."""
    if tgt is None or tgt.get("success") is None:
        return None
    if not tgt["success"]:
        return False
    p = progress_at(t, {**tgt, "final": 100.0})
    return p is not None and p >= SUCCESS_AT * 100


def frame_times(duration, n, end=None, fps=30.0):
    """n frame times spread evenly over [0, end] (end = duration by default), always including 0 and the last frame."""
    end = duration if end is None else min(end, duration)
    last = max(0.0, end - 1.0 / fps)  # start of the final frame
    if n <= 1:
        return [round(last, 3)]
    return [round(last * i / (n - 1), 3) for i in range(n)]


def sample_frames(path, offset, duration, times, side=448):
    """Decode the frames nearest to `times` (seconds from episode start) as PIL images no larger than side x side."""
    import av
    targets = sorted(times)
    frames, prev = [], None  # prev = (t, av frame) decoded just before the current one
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        origin = (stream.start_time or 0) * tb
        container.seek(max(0, int((origin + offset + targets[0] - 1.0) / tb)), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin - offset
            while len(frames) < len(targets) and t >= targets[len(frames)] - 1e-4:
                want = targets[len(frames)]
                pick = prev[1] if prev is not None and prev[0] >= -1e-4 and want - prev[0] < t - want else frame
                frames.append((want, _thumb(pick, side)))
            if len(frames) == len(targets) or t >= duration:
                break
            prev = (t, frame)
    if len(frames) < len(targets) and prev is not None:  # targets past the last decodable frame: use that frame
        last = _thumb(prev[1], side)
        while len(frames) < len(targets):
            frames.append((targets[len(frames)], last))
    if not frames:
        raise ValueError("영상에서 프레임을 읽지 못했습니다.")
    while len(frames) < len(targets):  # video shorter than its metadata: repeat the last frame
        frames.append((targets[len(frames)], frames[-1][1]))
    return frames


def _thumb(frame, side):
    image = frame.to_image()
    image.thumbnail((side, side))
    return image


# ------------------------------------------------------------------------------------------------ prompt / answer
def build_prompt(task, n, steps=None, now=None):
    steps_txt = ""
    if steps:
        steps_txt = "The task consists of these steps, in order: " + "; ".join(
            f"{i}. {s}" for i, s in enumerate(steps, 1)) + ".\n"
    when = f" up to the current moment (t={now:.1f}s)" if now is not None else ""
    return (
        f"You are watching a robot perform this task: \"{task or 'the task shown'}\".\n{steps_txt}"
        f"Below are {n} camera frames from the start of the episode{when}, in time order, each preceded by its "
        "timestamp in seconds.\n"
        "For EACH frame, estimate how much of the task has been completed at that moment, as a percentage "
        "(0 = not started, 100 = task fully completed). Progress can go down if the robot undoes earlier work.\n"
        "Then decide whether the task has been completed successfully at the LAST frame.\n"
        f'Answer with JSON only, with exactly {n} progress numbers: {{"progress":[0,10,...],"success":false}}'
    )


def frames_content(frames):
    content = []
    for t, image in frames:
        content += [{"type": "text", "text": f"t={t:.1f}s"}, {"type": "image", "image": image}]
    return content


def messages(task, frames, steps=None, answer=None):
    now = frames[-1][0] if frames else None
    msgs = [{"role": "user", "content": [{"type": "text", "text": build_prompt(task, len(frames), steps, now)}]
             + frames_content(frames)}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def answer_json(progress, success):
    return json.dumps({"progress": [int(round(p)) for p in progress], "success": bool(success)})


def parse_answer(text, n):
    """Model reply -> (progress list of n floats in [0, 100], success bool or None). Tolerates code fences,
    thinking blocks, a single number instead of a list, too many / too few values (resampled), and 0..1 scales."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    prog, succ = None, None
    if m:
        blob = m.group(0)
        try:
            obj = json.loads(blob)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            prog = obj.get("progress")
            succ = obj.get("success")
        else:
            pm = re.search(r'"progress"\s*:\s*\[([^\]]*)\]', blob)
            prog = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pm.group(1))] if pm else None
            sm = re.search(r'"success"\s*:\s*(true|false)', blob, re.I)
            succ = sm.group(1).lower() == "true" if sm else None
    if prog is None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        prog = [float(x) for x in nums] if nums else None
    if prog is None:
        raise ValueError(f"모델 답에서 진행도를 찾지 못했습니다: {text[:200]!r}")
    if not isinstance(prog, list):
        prog = [prog]
    vals = []
    for v in prog:
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            pass
    if not vals:
        raise ValueError(f"모델 답의 진행도가 숫자가 아닙니다: {text[:200]!r}")
    if max(vals) <= 1.0 and any(0 < v < 1 for v in vals):
        vals = [v * 100 for v in vals]
    vals = resample(vals, n)
    vals = [min(100.0, max(0.0, v)) for v in vals]
    if isinstance(succ, str):
        succ = succ.strip().lower() in ("true", "yes", "1")
    elif succ is not None:
        succ = bool(succ)
    return vals, succ


def resample(vals, n):
    if len(vals) == n:
        return list(vals)
    if len(vals) == 1 or n == 1:
        return [vals[-1]] * n
    out = []
    for i in range(n):
        x = i * (len(vals) - 1) / (n - 1)
        a = int(math.floor(x))
        b = min(a + 1, len(vals) - 1)
        out.append(vals[a] + (vals[b] - vals[a]) * (x - a))
    return out


# ------------------------------------------------------------------------------------------------ training samples
def training_windows(tgt, n_frames, per_episode, rng, fps=30.0, min_frac=0.15, full_share=0.4):
    """Random prefixes of one episode for training: (frame times, progress targets, success at last frame).
    About full_share of the windows are the whole episode, so the model sees finished (and failed) endings."""
    dur = tgt["duration"]
    out = []
    for i in range(per_episode):
        end = dur if (i == 0 or rng.random() < full_share) else rng.uniform(min_frac * dur, dur)
        times = frame_times(dur, n_frames, end, fps)
        prog = [progress_at(t, tgt) for t in times]
        succ = success_at(times[-1], tgt)
        if any(p is None for p in prog):
            prog = None
        out.append({"times": times, "progress": prog, "success": succ})
    return out


# ------------------------------------------------------------------------------------------------ metrics
def spearman(xs, ys):
    if len(xs) < 2:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if vx == 0 or vy == 0 else round(cov / (vx * vy), 6)


def episode_metrics(pred, tgt):
    """pred: {"times", "progress", "success"}; tgt from Dataset.target (None = unlabeled)."""
    out = {"voc": spearman(pred["times"], pred["progress"])}  # value-order correlation: rises with time?
    if tgt is not None:
        gt = [progress_at(t, tgt) for t in pred["times"]]
        if all(g is not None for g in gt):
            out["mae"] = sum(abs(a - b) for a, b in zip(pred["progress"], gt)) / len(gt)
            out["final_err"] = abs(pred["progress"][-1] - gt[-1])
        gs = success_at(pred["times"][-1], tgt)
        if gs is not None and pred.get("success") is not None:
            out["success_ok"] = bool(pred["success"]) == gs
            out["success_gt"] = gs
    return out


def summarize(per_episode):
    """Mean of episode metrics, plus success precision/recall over the episodes that have both."""
    def mean(key):
        v = [m[key] for m in per_episode if m.get(key) is not None]
        return (sum(v) / len(v)) if v else None
    s = {"episodes": len(per_episode), "mae": mean("mae"), "final_err": mean("final_err"), "voc": mean("voc")}
    pairs = [(m["success_gt"], m["success_ok"]) for m in per_episode if "success_ok" in m]
    if pairs:
        s["success_acc"] = sum(ok for _, ok in pairs) / len(pairs)
        tp = sum(1 for gt, ok in pairs if gt and ok)
        fp = sum(1 for gt, ok in pairs if not gt and not ok)
        fn = sum(1 for gt, ok in pairs if gt and not ok)
        s["success_precision"] = tp / (tp + fp) if tp + fp else None
        s["success_recall"] = tp / (tp + fn) if tp + fn else None
        s["success_n"] = len(pairs)
    return s
