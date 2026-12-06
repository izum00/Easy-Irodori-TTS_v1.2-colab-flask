"""Irodori-TTS の呼び出し部分。

Gradio版は生成のたびに次の処理をしていたため、毎回の待ち時間が増えていました。
  * snapshot_download による Hugging Face への問い合わせ（通信）
  * 生成の前後で GPU キャッシュを空にする処理
このモジュールでは、解決済みのモデルの場所を覚えておき、ローカルにあれば通信しません。
"""
from __future__ import annotations

import dataclasses
import secrets
import threading
import time
from pathlib import Path

import easy_memory as mem
from easy_models import CUSTOM, MF, MAX_CANDIDATES


class Cancelled(Exception):
    """利用者が中止した。"""


def _optional(raw, label, cast):
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    try:
        return cast(text)
    except ValueError as exc:
        raise ValueError(f"{label} は数値で入力してください。") from exc


def parse_float(raw, label):
    return _optional(raw, label, float)


def _to_int(text):
    try:
        return int(text)
    except ValueError:
        number = float(text)  # "40.0" のような入力も許す。小数は不可。
        if number != int(number):
            raise
        return int(number)


def parse_int(raw, label):
    return _optional(raw, label, _to_int)


def parse_str(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in {"none", "null", "off", "disable", "disabled", "base"}:
        return None
    return text


@dataclasses.dataclass
class Prepared:
    """検証・整形済みの生成パラメータ。"""
    p: dict
    checkpoint_source: str
    ref_paths: list
    num_steps: int | None
    candidates: int
    seed: int | None
    seconds: float | None
    cfg_scale: float | None
    max_text_len: int | None
    max_caption_len: int | None
    truncation_factor: float | None
    rescale_k: float | None
    rescale_sigma: float | None
    speaker_kv_scale: float | None
    lora_adapter: str | None
    sequential: bool
    length_check: bool


def prepare(mode, values, ref_paths):
    """画面からの入力を検証して整える。誤りがあれば ValueError（日本語のメッセージ）。"""
    p = dict(values)
    text = str(p.get("text") or "").strip()
    if not text:
        raise ValueError("文章が空欄です。文章欄に読み上げたい文章を入力してください。")
    if mode in ("clone", "both") and not ref_paths:
        raise ValueError("お手本の音声がありません。声の設定に音声ファイルを追加してください。")
    if mode not in ("clone", "both"):
        ref_paths = []
    if mode not in ("design", "both"):
        p["caption"] = ""
    p["text"] = text
    source = str(p.get("checkpoint") or "").strip()
    if source == CUSTOM:
        source = str(p.get("custom_checkpoint") or "").strip()
        if not source:
            raise ValueError("モデルの場所（HFのリポジトリ名 または ファイルのパス）を入力してください。")
    if not source:
        raise ValueError("使うモデルを選んでください。")
    if source == MF or p.get("checkpoint") == MF:
        # MF（高速版）は反映度などを使わない。Gradio版と同じ固定値。
        p.update(cfg_scale_text=0, cfg_scale_caption=0, cfg_scale_speaker=0, cfg_guidance_mode="independent",
                 t_schedule_mode="linear", sway_coeff=0, cfg_scale_raw="", speaker_kv_scale_raw="",
                 truncation_factor_raw="", rescale_k_raw="", rescale_sigma_raw="")
    candidates = int(float(p.get("num_candidates") or 1))
    if not 1 <= candidates <= MAX_CANDIDATES:
        raise ValueError(f"候補数は1～{MAX_CANDIDATES}で指定してください。")
    steps = parse_int(p.get("num_steps"), "生成の計算回数")
    if steps is not None and steps < 1:
        raise ValueError("生成の計算回数は1以上にしてください。")
    for name in ("duration_scale", "sway_coeff", "cfg_scale_text", "cfg_scale_caption", "cfg_scale_speaker",
                 "cfg_min_t", "cfg_max_t"):
        try:
            p[name] = float(p.get(name))
        except (TypeError, ValueError) as exc:
            raise ValueError("数値欄には数値を入力してください。") from exc
    return Prepared(
        p=p, checkpoint_source=source, ref_paths=list(ref_paths), num_steps=steps, candidates=candidates,
        seed=parse_int(p.get("seed_raw"), "再現用の番号（シード）"),
        seconds=parse_float(p.get("seconds_raw"), "生成する秒数"),
        cfg_scale=parse_float(p.get("cfg_scale_raw"), "反映度の一括上書き"),
        max_text_len=parse_int(p.get("max_text_len_raw"), "文章の処理上限"),
        max_caption_len=parse_int(p.get("max_caption_len_raw"), "説明の処理上限"),
        truncation_factor=parse_float(p.get("truncation_factor_raw"), "ノイズの打ち切り係数"),
        rescale_k=parse_float(p.get("rescale_k_raw"), "再スケーリング係数"),
        rescale_sigma=parse_float(p.get("rescale_sigma_raw"), "再スケーリングの強さ"),
        speaker_kv_scale=parse_float(p.get("speaker_kv_scale_raw"), "お手本の内部補正値"),
        lora_adapter=parse_str(p.get("lora_adapter_raw")),
        sequential=bool(p.get("sequential", True)), length_check=bool(p.get("length_check", False)),
    )


class _StepProxy:
    """length_check.synthesize が呼ぶ runtime.synthesize に、進捗コールバックを足す。"""

    def __init__(self, runtime, callback):
        self._runtime, self._callback = runtime, callback

    def __getattr__(self, name):
        return getattr(self._runtime, name)

    def synthesize(self, request, log_fn=None):
        return self._runtime.synthesize(request, log_fn=log_fn, step_callback=self._callback)


class Engine:
    def __init__(self, root):
        self.root = Path(root)
        self._rt = None
        self._ckpt = {}
        self._ckpt_lock = threading.Lock()
        self._model_lock = threading.RLock()
        self._last_key = None
        self.state = dict(status="idle", message="", loaded="")
        self.device_name = ""

    # ---- 読み込み ---------------------------------------------------------
    def _runtime_module(self):
        if self._rt is None:
            import torch
            import irodori_tts.inference_runtime as rt
            original = rt.resolve_runtime_dtype

            def resolve(*, precision, device):
                # T4などbf16に弱いGPU向けの実験的なfp16。それ以外は本家の処理のまま。
                if str(precision).strip().lower() == "fp16":
                    if device.type != "cuda":
                        raise ValueError("fp16はCUDA（NVIDIA GPU）でのみ使えます。")
                    return torch.float16
                return original(precision=precision, device=device)

            rt.resolve_runtime_dtype = resolve
            self._rt = rt
            try:
                if torch.cuda.is_available():
                    self.device_name = torch.cuda.get_device_name(0)
            except Exception:
                pass
        return self._rt

    def devices(self):
        rt = self._runtime_module()
        default = rt.default_runtime_device()
        devices = [d for d in rt.list_available_runtime_devices() if d in ("cpu", default)]
        precisions = {}
        for device in devices:
            choices = list(rt.list_available_runtime_precisions(device))
            if device.startswith("cuda"):
                choices.append("fp16")
            precisions[device] = choices
        return default, devices, precisions

    def resolve_checkpoint(self, source, refresh=False):
        """モデルの場所を返す。ダウンロード済みなら通信しない（ここが毎回の待ちの原因だった）。"""
        source = str(source).strip()
        if Path(source).suffix.lower() in {".pt", ".safetensors"}:
            return source
        with self._ckpt_lock:
            if not refresh and source in self._ckpt and Path(self._ckpt[source]).is_file():
                return self._ckpt[source]
            rt = self._runtime_module()
            found = None
            if not refresh:
                found = self._local_checkpoint(source)
            if found is None:
                self.state.update(status="loading", message=f"モデルを取得しています：{source}")
                found = rt.download_hf_checkpoint(source)  # 初回だけ通信する
            self._ckpt[source] = found
            print(f"[easy] checkpoint: {source} -> {found}", flush=True)
            return found

    def _local_checkpoint(self, source):
        try:
            from huggingface_hub import snapshot_download
            rt = self._runtime_module()
            repo_id, subfolder = rt._split_hf_checkpoint_source(source)
            if subfolder is None:
                relative, patterns = Path("model.safetensors"), ["model.safetensors", "tokenizer/*"]
            else:
                relative = Path(subfolder) / "model.safetensors"
                patterns = [relative.as_posix(), f"{subfolder}/tokenizer/*", "tokenizer/*"]
            snapshot = Path(snapshot_download(repo_id=repo_id, allow_patterns=patterns, local_files_only=True))
            candidate = snapshot / relative
            return str(candidate) if candidate.is_file() else None
        except Exception:
            return None

    def runtime_key(self, checkpoint_path, p):
        rt = self._runtime_module()
        return rt.RuntimeKey(
            checkpoint=checkpoint_path, model_device=str(p["model_device"]),
            model_precision=str(p["model_precision"]),
            codec_device=str(p["codec_device"]), codec_precision=str(p["codec_precision"]),
            compile_model=False, compile_dynamic=False)

    def load(self, source, p, refresh=False):
        """モデルを使える状態にして (runtime, 読み込み直したか) を返す。"""
        rt = self._runtime_module()
        with self._model_lock:
            try:
                path = self.resolve_checkpoint(source, refresh=refresh)
                key = self.runtime_key(path, p)
                if self._last_key is not None and self._last_key != key:
                    # 新しいモデルを読む前に古い方を外す（T4で2つ同時に載せないため）
                    rt.clear_cached_runtime()
                    self._last_key = None
                    mem.release()
                if self._last_key != key:
                    self.state.update(status="loading", message="モデルを読み込んでいます…")
                started = time.perf_counter()
                runtime, reloaded = rt.get_cached_runtime(key)
            except BaseException:
                self.state.update(status="idle", message="")
                raise
            self._last_key = key
            self.state.update(status="ready", message="", loaded=source)
            if reloaded:
                print(f"[easy] model loaded in {time.perf_counter() - started:.1f}s", flush=True)
            return runtime, reloaded

    def unload(self):
        with self._model_lock:
            if self._rt is not None:
                self._rt.clear_cached_runtime()
            self._last_key = None
            self.state.update(status="idle", message="", loaded="")
        mem.release()

    def preload(self, p):
        """起動直後にモデルを読み込んでおく（最初の生成の待ちを無くす）。"""
        try:
            source = p["checkpoint"]
            self.load(source, p)
        except Exception as exc:  # 先読みの失敗は無視（生成時にもう一度試す）
            self.state.update(status="idle", message=f"先読みできませんでした：{exc}")
            print(f"[easy] preload skipped: {exc}", flush=True)

    # ---- 生成 -------------------------------------------------------------
    def sampling_request(self, prep, runtime, seed, candidates, effective_no_ref):
        rt = self._runtime_module()
        p = prep.p
        caption = str(p.get("caption") or "").strip()
        refs = [] if effective_no_ref else prep.ref_paths
        return rt.SamplingRequest(
            text=p["text"], caption=caption or None, ref_wav=None, ref_wavs=refs or None, ref_latent=None,
            no_ref=effective_no_ref, ref_normalize_db=-16.0, ref_ensure_max=True, num_candidates=candidates,
            decode_mode="sequential", seconds=prep.seconds, duration_scale=float(p["duration_scale"]),
            max_ref_seconds=None, max_text_len=prep.max_text_len, max_caption_len=prep.max_caption_len,
            num_steps=prep.num_steps, seed=seed, cfg_guidance_mode=str(p["cfg_guidance_mode"]),
            cfg_scale_text=float(p["cfg_scale_text"]), cfg_scale_caption=float(p["cfg_scale_caption"]),
            cfg_scale_speaker=0.0 if effective_no_ref else float(p["cfg_scale_speaker"]),
            cfg_scale=prep.cfg_scale, cfg_min_t=float(p["cfg_min_t"]), cfg_max_t=float(p["cfg_max_t"]),
            truncation_factor=prep.truncation_factor, rescale_k=prep.rescale_k, rescale_sigma=prep.rescale_sigma,
            context_kv_cache=bool(p["context_kv_cache"]),
            speaker_kv_scale=None if effective_no_ref else prep.speaker_kv_scale,
            speaker_kv_min_t=None, speaker_kv_max_layers=None, t_schedule_mode=str(p["t_schedule_mode"]),
            sway_coeff=float(p["sway_coeff"]), trim_tail=True, lora_adapter=prep.lora_adapter)

    def synthesize(self, prep, on_step, on_log, on_audio, should_cancel):
        """候補を作り、できた順に on_audio(index, seed, tensor, sample_rate, stage_timings) を呼ぶ。

        sequential=True のときは1候補ずつ生成する。合計の計算量は同じだが、
        最初の音声を数秒で聞けて、聞き比べを早く始められる。
        """
        p = prep.p
        runtime, reloaded = self.load(prep.checkpoint_source, p)
        if not runtime.model_cfg.use_caption_condition:
            raise ValueError("このモデルは声の説明（キャプション）に対応していません。別のモデルを選んでください。")
        no_ref = not prep.ref_paths or not runtime.model_cfg.use_speaker_condition_resolved
        on_log(f"runtime: {'reloaded' if reloaded else 'reused'} / candidates={prep.candidates} "
               f"steps={prep.num_steps} sequential={prep.sequential} length_check={prep.length_check}")

        def step_callback(done, total):
            if should_cancel():
                raise Cancelled()
            on_step(done, total)

        def synth_one(request):
            if prep.length_check and request.num_candidates == 1:
                from irodori_tts import length_check
                result, info = length_check.synthesize(_StepProxy(runtime, step_callback), request, log_fn=on_log)
                on_log(f"[length_check] {info}")
                return result
            return runtime.synthesize(request, log_fn=on_log, step_callback=step_callback)

        timings = []
        if prep.sequential or prep.candidates == 1:
            for index in range(1, prep.candidates + 1):
                if should_cancel():
                    raise Cancelled()
                seed = (prep.seed + index - 1) if prep.seed is not None else secrets.randbits(63)
                result = synth_one(self.sampling_request(prep, runtime, seed, 1, no_ref))
                timings.append(result.stage_timings)
                on_audio(index, result.used_seed, result.audios[0], result.sample_rate, result.stage_timings)
            return timings
        seed = prep.seed if prep.seed is not None else secrets.randbits(63)
        result = synth_one(self.sampling_request(prep, runtime, seed, prep.candidates, no_ref))
        for index, audio in enumerate(result.audios, start=1):
            on_audio(index, result.used_seed, audio, result.sample_rate, result.stage_timings)
        return [result.stage_timings]
