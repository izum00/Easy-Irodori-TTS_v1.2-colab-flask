"""生成ジョブの管理。1つずつ順番に実行し、できた音声から画面へ渡します。

Gradio版との違い
  * 画面は進捗を取りに来るだけ。音声は完成した候補から順に表示できる。
  * 保存（Drive等への書き出し）は生成と並行して裏で行う。完了を待たずに結果を見られる。
  * 音声の変換・保存は別スレッドで行い、次の候補の生成（GPU）を止めない。
"""
from __future__ import annotations

import shutil
import threading
import time
import traceback
import uuid
import queue
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import easy_audio
import easy_dictionary
import easy_export
import easy_memory as mem
import easy_options as opt
from easy_engine import Cancelled

HISTORY_LIMIT = 40


def error_message(exc):
    message = str(exc).lower()
    if "out of memory" in message:
        return "GPUメモリが不足しました。候補数や文章の長さを減らすか、「モデルをメモリから解放」を押してから再度お試しください。"
    if isinstance(exc, ValueError) and any(ord(c) > 127 for c in str(exc)):
        return str(exc)  # 日本語で書かれた入力エラーはそのまま見せる
    if any(word in message for word in ("connection", "download", "offline", "timeout", "hf_hub", "huggingface")):
        return "モデルの取得または通信でエラーが発生しました。インターネット接続を確認して再度お試しください。"
    if isinstance(exc, ValueError):
        return "入力値を確認してください。数値欄には数値を入力し、任意の項目は空欄にできます。"
    if "torchao" in message:
        return "このモデルの実行にはtorchaoが必要です。セットアップ（①）をもう一度実行してください。"
    return "生成できませんでした。入力や設定を確認してください。原因は下の「実行記録」で確認できます。"


class Job:
    def __init__(self, prep, mode, speed, dictionary_enabled, settings, root):
        self.id = uuid.uuid4().hex[:16]
        self.prep = prep
        self.mode = mode
        self.speed = float(speed)
        self.dictionary_enabled = bool(dictionary_enabled)
        self.settings = settings
        self.original_text = prep.p["text"]
        self.spoken_text = self.original_text
        self.caption = str(prep.p.get("caption") or "")
        self.date = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.created = time.time()
        self.dir = Path(root) / "outputs" / "internal" / "jobs" / self.id
        self.status = "queued"  # queued / running / done / error / cancelled
        self.phase = "順番待ち"
        self.step = 0
        self.steps = 0
        self.items = []
        self.message = ""
        self.error = ""
        self.detail = ""
        self.log = []
        self.exports = {}  # index -> 保存したパス
        self.export_notes = []
        self.exports_pending = 0
        self.cancel = threading.Event()
        self.t = dict(submit=time.perf_counter())
        self.timings = {}
        self.lock = threading.Lock()

    def label(self, index):
        return easy_export.filename(self.settings, dict(text=self.original_text), dict(name=""), index, self.date) + ".wav"

    def public(self, position=0, full=True):
        with self.lock:
            items = sorted(self.items, key=lambda x: x["index"])
            data = dict(
                id=self.id, status=self.status, phase=self.phase, position=position, step=self.step,
                steps=self.steps, total=self.prep.candidates, created=self.created,
                text=self.original_text, caption=self.caption, model=self.prep.checkpoint_source,
                mode=self.mode, speed=self.speed, message=self.message, error=self.error,
                items=[dict(index=i["index"], seed=i["seed"], duration=round(i["duration"], 2), size=i["size"],
                            name=self.label(i["index"]), url=f"/audio/{self.id}/{i['index']}",
                            download=f"/download/{self.id}/{i['index']}") for i in items],
                export=dict(enabled=bool(self.settings.get("auto_export")), done=len(self.exports),
                            pending=self.exports_pending, notes=list(self.export_notes[-5:])),
                timings=dict(self.timings))
            if full:
                data["detail"] = self.detail
                data["log"] = "\n".join(self.log[-200:])
                data["spoken_text"] = self.spoken_text
            return data


class JobManager:
    def __init__(self, engine, root):
        self.engine = engine
        self.root = Path(root)
        self.jobs = OrderedDict()
        self.queue = queue.Queue()
        self.lock = threading.RLock()
        self.current = None
        self._worker = None
        self._post = ThreadPoolExecutor(max_workers=3, thread_name_prefix="post")
        self._export = ThreadPoolExecutor(max_workers=2, thread_name_prefix="export")

    # ---- 受付 -------------------------------------------------------------
    def submit(self, prep, mode, speed, dictionary_enabled):
        speed = float(speed)
        if not 0.75 <= speed <= 1.5:
            raise ValueError("話速は0.75～1.50倍で指定してください。")
        job = Job(prep, mode, speed, dictionary_enabled, opt.read(), self.root)
        spoken, _, _ = easy_dictionary.apply_detail(job.original_text, dictionary_enabled)
        job.spoken_text = spoken
        with self.lock:
            self.jobs[job.id] = job
            self._trim()
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._loop, name="job-worker", daemon=True)
                self._worker.start()
        self.queue.put(job)
        return job

    def _trim(self):
        removable = [j for j in self.jobs.values() if j.status in ("done", "error", "cancelled")]
        while len(self.jobs) > HISTORY_LIMIT and removable:
            old = removable.pop(0)
            self.jobs.pop(old.id, None)
            shutil.rmtree(old.dir, ignore_errors=True)

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def position(self, job):
        if job.status != "queued":
            return 0
        with self.lock:
            waiting = [j for j in self.jobs.values() if j.status == "queued"]
        waiting.sort(key=lambda j: j.created)
        return waiting.index(job) + 1 if job in waiting else 0

    def listing(self):
        with self.lock:
            jobs = list(self.jobs.values())
        jobs.sort(key=lambda j: j.created, reverse=True)
        return [dict(id=j.id, status=j.status, created=j.created, text=j.original_text[:80],
                     count=len(j.items), total=j.prep.candidates, model=j.prep.checkpoint_source) for j in jobs]

    def busy(self):
        with self.lock:
            return any(j.status in ("queued", "running") for j in self.jobs.values())

    def cancel(self, job_id):
        job = self.get(job_id)
        if not job:
            raise ValueError("対象の生成が見つかりません。")
        job.cancel.set()
        if job.status == "queued":
            job.status, job.phase = "cancelled", "中止しました"
        return job

    def delete(self, job_id):
        job = self.get(job_id)
        if not job:
            return
        if job.status in ("queued", "running"):
            raise ValueError("生成中の項目は削除できません。先に中止してください。")
        with self.lock:
            self.jobs.pop(job_id, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    def prune_missing(self):
        """内部音声の整理で消えたファイルを、履歴からも外す。"""
        with self.lock:
            for job in list(self.jobs.values()):
                if job.status in ("queued", "running"):
                    continue
                job.items = [i for i in job.items if Path(i["file"]).is_file()]
                if not job.items:
                    self.jobs.pop(job.id, None)

    def item_path(self, job_id, index):
        job = self.get(job_id)
        if not job:
            return None, None
        with job.lock:
            for item in job.items:
                if item["index"] == index and Path(item["file"]).is_file():
                    return job, item
        return job, None

    # ---- 実行 -------------------------------------------------------------
    def _loop(self):
        while True:
            job = self.queue.get()
            if job.status == "cancelled":
                continue
            self.current = job
            try:
                self._run(job)
            except BaseException:  # ワーカーは止めない
                traceback.print_exc()
            finally:
                self.current = None
                self._finish_housekeeping(job)

    def _finish_housekeeping(self, job):
        try:
            if job.settings.get("unload_after"):
                self.engine.unload()
            elif self.queue.empty():
                mem.release()  # 画面に結果が出た後で、裏で解放する
        except Exception:
            traceback.print_exc()

    def _run(self, job):
        prep, t = job.prep, job.t
        job.status, job.phase = "running", "モデルの準備中"
        t["start"] = time.perf_counter()
        job.timings["wait"] = round(t["start"] - t["submit"], 2)
        job.dir.mkdir(parents=True, exist_ok=True)
        prep.p["text"] = job.spoken_text  # 読み辞書を反映した文章で生成する
        wav_format = job.settings.get("wav_format", "pcm24")
        futures = []

        def log(message):
            with job.lock:
                job.log.append(str(message))
            print(message, flush=True)

        def on_step(done, total):
            if "first_step" not in t:
                t["first_step"] = time.perf_counter()
                job.timings["prepare"] = round(t["first_step"] - t["start"], 2)
            job.step, job.steps = done, total
            job.phase = f"音声を生成中（{len(job.items) + 1}/{prep.candidates}）"

        def post(index, seed, audio, sample_rate):
            path = job.dir / f"{index:03d}.wav"
            easy_audio.write_wav(path, audio, sample_rate, wav_format)
            seconds = int(audio.shape[-1]) / float(sample_rate)
            final = easy_audio.change_speed(path, job.speed, wav_format) if job.speed != 1.0 else str(path)
            if str(final) != str(path):
                Path(path).unlink(missing_ok=True)
            item = dict(index=index, seed=seed, file=str(final), duration=seconds / job.speed,
                        size=Path(final).stat().st_size)
            with job.lock:
                job.items.append(item)
                if "first_audio" not in t:
                    t["first_audio"] = time.perf_counter()
                    job.timings["first_audio"] = round(t["first_audio"] - t["start"], 2)
            self._schedule_export(job, item)

        def on_audio(index, seed, audio, sample_rate, stage_timings):
            job.step = job.steps
            futures.append(self._post.submit(post, index, seed, audio, sample_rate))
            log("[easy] " + " / ".join(f"{name} {sec * 1000:.0f}ms" for name, sec in stage_timings))

        try:
            self.engine.synthesize(prep, on_step, log, on_audio, job.cancel.is_set)
            job.phase = "音声を保存中"
            for future in futures:
                future.result()
            t["synth_done"] = time.perf_counter()
            job.timings["generate"] = round(t["synth_done"] - t["start"], 2)
            job.status, job.phase = "done", "完了"
        except Cancelled:
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass
            job.status, job.phase = "cancelled", "中止しました"
        except Exception as exc:
            traceback.print_exc()
            job.detail = traceback.format_exc()
            job.error = error_message(exc)
            job.status, job.phase = "error", "エラー"
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass
        finally:
            job.timings["total"] = round(time.perf_counter() - t["start"], 2)
            if job.status == "cancelled" and not job.items:
                shutil.rmtree(job.dir, ignore_errors=True)

    def _schedule_export(self, job, item):
        if not job.settings.get("auto_export"):
            return
        with job.lock:
            job.exports_pending += 1

        def work():
            try:
                path, note = opt.export_one(item["file"], job.settings, job.original_text, item["index"], job.date)
                with job.lock:
                    if path:
                        job.exports[item["index"]] = path
                    if note:
                        job.export_notes.append(note)
            finally:
                with job.lock:
                    job.exports_pending -= 1

        self._export.submit(work)
