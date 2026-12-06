"""Easy-Irodori-TTS の Flask サーバー（Gradioの代わり）。

音声は /audio/<job>/<番号> から直接配信します（Range・キャッシュ対応）。
Gradioのように「ファイル情報の取得 → 本体の取得」を毎回順番に行わないため、
候補の切り替えや再生がすぐに始まります。
"""
from __future__ import annotations

import hmac
import io
import json
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, request, send_file, send_from_directory

import easy_dictionary
import easy_memory as mem
import easy_options as opt
from easy_engine import prepare
from easy_jobs import JobManager, error_message
from easy_models import CAPTION_PRESETS, GENERATION_DEFAULTS, MAX_CANDIDATES, MF, MODELS, MODES
from easy_text_tools import grouped_emojis, load_emoji_items

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".webm", ".wma", ".aif", ".aiff"}
ID_RE = re.compile(r"^[0-9a-f]{8,32}$")
COOKIE = "easy_key"


def create_app(engine, jobs=None, repo_dir=None, token=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 400 * 1024 * 1024
    app.json.ensure_ascii = False
    jobs = jobs or JobManager(engine, ROOT)
    token = token or None
    cache = {}
    refs_dir = ROOT / "outputs" / "internal" / "refs"

    # ---- アクセスキー -----------------------------------------------------
    @app.before_request
    def guard():
        if request.path == "/healthz" or not token:
            return None
        supplied = request.args.get("key")
        if supplied and hmac.compare_digest(supplied, token):
            clean = request.path or "/"
            response = redirect(clean)
            response.set_cookie(COOKIE, token, httponly=True, samesite="Lax", max_age=60 * 60 * 24 * 30)
            return response
        if hmac.compare_digest(request.cookies.get(COOKIE, ""), token):
            return None
        if request.path.startswith(("/api/", "/audio/", "/download/")):
            return jsonify(error="アクセスキーが必要です。ノートブックに表示されたリンクから開いてください。"), 401
        return Response("アクセスキーが必要です。ノートブックの③に表示されたリンクから開いてください。", 401,
                        mimetype="text/plain; charset=utf-8")

    @app.after_request
    def headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def fail(message, status=400, **extra):
        return jsonify(error=message, **extra), status

    # ---- 画面 -------------------------------------------------------------
    @app.get("/")
    def index():
        response = send_from_directory(STATIC, "index.html")
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/static/<path:name>")
    def static_files(name):
        response = send_from_directory(STATIC, name)
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.get("/healthz")
    def healthz():
        return "ok"

    # ---- 初期データ -------------------------------------------------------
    def device_info():
        if "devices" not in cache:
            default, devices, precisions = engine.devices()
            cache["devices"] = dict(default=default, devices=devices, precisions=precisions)
        return cache["devices"]

    def emojis():
        if "emojis" not in cache:
            cache["emojis"] = grouped_emojis(load_emoji_items(repo_dir)) if repo_dir else []
        return cache["emojis"]

    def author():
        try:
            data = json.loads((ROOT / "config" / "credits.json").read_text(encoding="utf-8-sig"))
            return str(data.get("author", "")).strip()
        except (OSError, ValueError, AttributeError):
            return ""

    @app.get("/api/config")
    def config():
        info = device_info()
        defaults = dict(GENERATION_DEFAULTS, model_device=info["default"], codec_device=info["default"])
        return jsonify(
            models=MODELS, modes=MODES, mf=MF, presets=CAPTION_PRESETS, max_candidates=MAX_CANDIDATES,
            devices=info["devices"], precisions=info["precisions"], defaults=defaults,
            settings=opt.read(), restore=opt.restore(), emojis=emojis(), auth=bool(token), author=author(),
            wav_formats=[dict(id=k, label=v[2]) for k, v in __import__("easy_audio").WAV_FORMATS.items()])

    @app.get("/api/status")
    def status():
        stats = mem.stats()
        current = jobs.current
        return jsonify(engine=dict(engine.state), device=engine.device_name, busy=jobs.busy(),
                       running=current.id if current else None, memory=stats)

    # ---- 設定 -------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings():
        return jsonify(opt.read())

    @app.post("/api/settings")
    def post_settings():
        try:
            message = opt.save(request.get_json(force=True) or {})
        except (ValueError, OSError) as exc:
            return fail(str(exc))
        return jsonify(message=message, settings=opt.read())

    @app.post("/api/remember")
    def remember():
        data = request.get_json(force=True, silent=True) or {}
        try:
            if opt.read()["restore_input"] and isinstance(data.get("values"), dict):
                opt.remember(data.get("mode", "design"), bool(data.get("enabled", True)),
                             data.get("speed", 1), data["values"], int(data.get("revision", 0) or 0))
        except (ValueError, OSError, TypeError):
            pass
        return jsonify(ok=True)

    @app.get("/api/filename-preview")
    def filename_preview():
        custom = request.args.get("custom") == "1"
        return jsonify(name=opt.preview_filename(custom, request.args.get("pattern", "")))

    # ---- 読み辞書 ---------------------------------------------------------
    def dictionary_listing():
        try:
            entries = easy_dictionary.load()
            return dict(entries=[dict(word=k, reading=v) for k, v in entries.items()], error="")
        except ValueError as exc:
            return dict(entries=[], error=str(exc))

    @app.get("/api/dictionary")
    def dictionary_get():
        return jsonify(dictionary_listing())

    @app.post("/api/dictionary")
    def dictionary_post():
        data = request.get_json(force=True) or {}
        try:
            message = easy_dictionary.save(data.get("word"), data.get("reading"))
        except (ValueError, OSError) as exc:
            return fail(str(exc), **dictionary_listing())
        return jsonify(message=message, **dictionary_listing())

    @app.delete("/api/dictionary")
    def dictionary_delete():
        data = request.get_json(force=True) or {}
        try:
            message = easy_dictionary.delete(data.get("word"))
        except (ValueError, OSError) as exc:
            return fail(str(exc), **dictionary_listing())
        return jsonify(message=message, **dictionary_listing())

    @app.post("/api/preview")
    def preview():
        """読み辞書を反映した後の文章（確認用）。置き換わった部分も返す。"""
        data = request.get_json(force=True) or {}
        try:
            text, segments, count = easy_dictionary.apply_detail(data.get("text", ""), bool(data.get("enabled", True)))
        except ValueError as exc:
            return fail(str(exc))
        return jsonify(text=text, segments=segments, count=count)

    # ---- お手本の音声 -----------------------------------------------------
    def ref_path(ref_id):
        if not ID_RE.match(str(ref_id)):
            return None
        folder = refs_dir / ref_id
        files = [p for p in folder.glob("*") if p.is_file()] if folder.is_dir() else []
        return files[0] if files else None

    @app.post("/api/upload")
    def upload():
        saved = []
        for file in request.files.getlist("files"):
            name = Path(file.filename or "audio").name
            if Path(name).suffix.lower() not in AUDIO_EXT:
                return fail(f"音声ファイルを選んでください（{name}）。")
            safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)[-120:] or "audio.wav"
            ref_id = uuid.uuid4().hex
            target = refs_dir / ref_id / safe
            target.parent.mkdir(parents=True, exist_ok=True)
            file.save(target)
            saved.append(dict(id=ref_id, name=name, size=target.stat().st_size))
        if not saved:
            return fail("ファイルが選ばれていません。")
        return jsonify(files=saved)

    @app.get("/api/ref/<ref_id>")
    def ref_file(ref_id):
        path = ref_path(ref_id)
        if not path:
            return fail("お手本の音声が見つかりません。", 404)
        return send_file(path, conditional=True, max_age=3600)

    # ---- 生成 -------------------------------------------------------------
    @app.post("/api/generate")
    def generate():
        data = request.get_json(force=True) or {}
        mode = data.get("mode", "design")
        if mode not in {m[1] for m in MODES}:
            return fail("声の作り方が不正です。")
        values = dict(GENERATION_DEFAULTS)
        values.update({k: v for k, v in (data.get("values") or {}).items() if k in GENERATION_DEFAULTS})
        refs = []
        for ref_id in data.get("ref_ids") or []:
            path = ref_path(ref_id)
            if path:
                refs.append(str(path))
        try:
            prep = prepare(mode, values, refs)
            job = jobs.submit(prep, mode, data.get("speed", 1), bool(data.get("dictionary_enabled", True)))
        except (ValueError, OSError, TypeError) as exc:
            return fail(error_message(exc))
        try:
            if opt.read()["restore_input"]:
                opt.remember(mode, bool(data.get("dictionary_enabled", True)), data.get("speed", 1), values,
                             int(time.time() * 1e6))
        except Exception:
            pass
        return jsonify(job=job.public(jobs.position(job)))

    @app.get("/api/jobs")
    def job_list():
        return jsonify(jobs=jobs.listing())

    @app.get("/api/jobs/<job_id>")
    def job_get(job_id):
        job = jobs.get(job_id)
        if not job:
            return fail("生成の記録が見つかりません。", 404)
        return jsonify(job=job.public(jobs.position(job), full=request.args.get("full", "1") == "1"))

    @app.post("/api/jobs/<job_id>/cancel")
    def job_cancel(job_id):
        try:
            job = jobs.cancel(job_id)
        except ValueError as exc:
            return fail(str(exc), 404)
        return jsonify(job=job.public(jobs.position(job), full=False))

    @app.delete("/api/jobs/<job_id>")
    def job_delete(job_id):
        try:
            jobs.delete(job_id)
        except ValueError as exc:
            return fail(str(exc), 409)
        return jsonify(ok=True)

    def item_or_404(job_id, index):
        job, item = jobs.item_path(job_id, index)
        return job, item

    @app.get("/audio/<job_id>/<int:index>")
    def audio(job_id, index):
        job, item = item_or_404(job_id, index)
        if not item:
            return fail("音声が見つかりません。", 404)
        # 生成後は内容が変わらないので、ブラウザに長く覚えさせる
        return send_file(item["file"], mimetype="audio/wav", conditional=True, max_age=31536000)

    @app.get("/download/<job_id>/<int:index>")
    def download(job_id, index):
        job, item = item_or_404(job_id, index)
        if not item:
            return fail("音声が見つかりません。", 404)
        return send_file(item["file"], mimetype="audio/wav", as_attachment=True, download_name=job.label(index),
                         conditional=True)

    @app.get("/api/jobs/<job_id>/zip")
    def job_zip(job_id):
        job = jobs.get(job_id)
        if not job:
            return fail("生成の記録が見つかりません。", 404)
        wanted = None
        if request.args.get("items"):
            try:
                wanted = {int(x) for x in request.args["items"].split(",") if x.strip()}
            except ValueError:
                return fail("選択が不正です。")
        with job.lock:
            items = sorted((i for i in job.items if (wanted is None or i["index"] in wanted)
                            and Path(i["file"]).is_file()), key=lambda x: x["index"])
        if not items:
            return fail("ダウンロードできる音声がありません。", 404)
        buffer = io.BytesIO()
        # WAVはほとんど圧縮できないので、無圧縮で速く固める
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            names = set()
            for item in items:
                name = job.label(item["index"])
                if name in names:
                    name = f"{item['index']:03d}_{name}"
                names.add(name)
                archive.write(item["file"], name)
            info = [f"読み上げた文章：{job.original_text}"]
            if job.spoken_text != job.original_text:
                info.append(f"読み辞書を反映した文章：{job.spoken_text}")
            if job.caption:
                info.append(f"声・話し方の説明：{job.caption}")
            info += [f"モデル：{job.prep.checkpoint_source}", f"話速：{job.speed}倍", ""]
            info += [f"{job.label(i['index'])}  シード={i['seed']}  長さ={i['duration']:.2f}秒" for i in items]
            archive.writestr("生成情報.txt", "\n".join(info) + "\n")
        buffer.seek(0)
        return send_file(buffer, mimetype="application/zip", as_attachment=True,
                         download_name=f"irodori_{job.date}.zip")

    # ---- モデル・メモリ ---------------------------------------------------
    @app.post("/api/unload")
    def unload():
        if jobs.busy():
            return fail("音声生成が終わってから解放してください。", 409)
        before = mem.process_gb()
        engine.unload()
        return jsonify(message="モデルをメモリから解放しました。次回生成時に再読み込みします。\n" + mem.summary(before))

    @app.post("/api/refresh-model")
    def refresh_model():
        """モデルの更新を確認する（通常は通信しない。更新を取り込みたいときだけ）。"""
        if jobs.busy():
            return fail("音声生成が終わってから実行してください。", 409)
        data = request.get_json(force=True, silent=True) or {}
        values = dict(GENERATION_DEFAULTS)
        values.update({k: v for k, v in (data.get("values") or {}).items() if k in GENERATION_DEFAULTS})
        source = values["checkpoint"]
        if source == "__custom__":
            source = values.get("custom_checkpoint", "")
        try:
            engine.unload()
            engine.load(source, values, refresh=True)
        except Exception as exc:
            return fail(error_message(exc))
        return jsonify(message="モデルを確認し、読み込みました。")

    # ---- 内部音声の整理 ---------------------------------------------------
    @app.get("/api/cleanup")
    def cleanup_get():
        text, stamp, can = opt.cleanup_preview()
        return jsonify(text=text, stamp=stamp, can_delete=can)

    @app.post("/api/cleanup")
    def cleanup_post():
        if jobs.busy():
            return fail("音声生成が終わってから整理してください。", 409)
        try:
            message = opt.cleanup((request.get_json(force=True) or {}).get("stamp"))
        except ValueError as exc:
            return fail(str(exc))
        jobs.prune_missing()
        return jsonify(message=message)

    app.jobs = jobs
    return app


def serve(app, port, host="0.0.0.0"):
    from werkzeug.serving import make_server
    server = make_server(host, port, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    thread.start()
    return server, thread
