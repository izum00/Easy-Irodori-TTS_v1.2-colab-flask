"""Colab launcher for Easy-Irodori-TTS v1.2 (Flask UI)。

公開リンクの作成（Cloudflare Tunnel / Colabの中継）はノートブック側で行います。
このスクリプトはサーバーを起動し、ポートで待ち受けるだけです。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "Irodori-TTS"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="依存関係とGPUの確認だけ行う")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--cpu", action="store_true", help="GPUがなくてもCPUで起動する")
    parser.add_argument("--token", default=os.environ.get("EASY_IRODORI_TOKEN", ""),
                        help="アクセスキー（指定するとキー付きのリンクからだけ開けます）")
    parser.add_argument("--no-preload", action="store_true", help="起動時のモデル先読みをしない")
    args = parser.parse_args()
    os.environ.setdefault("EASY_IRODORI_ROOT", str(ROOT))
    # 入力の長さが毎回違う使い方では、cuDNNの実行計画づくりが生成のたびの待ちになるため切る。
    # （本家の最新版が用意しているスイッチ。1にすると従来動作）
    os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg が見つかりません。ノートブックのセットアップセルを実行してください。")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(REPO))
    internal = ROOT / "outputs" / "internal"
    internal.mkdir(parents=True, exist_ok=True)
    os.chdir(internal)
    import torch
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError(
            "GPUが使えません。メニューの「ランタイム > ランタイムのタイプを変更」でGPUを選び、"
            "セッションを再起動してください。（CPUで動かす場合は --cpu）")
    if args.check:
        import flask  # noqa: F401
        import torchaudio  # noqa: F401
        import torchcodec  # noqa: F401
        import soundfile  # noqa: F401
        import irodori_tts.inference_runtime  # noqa: F401
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"Dependency check passed. PyTorch: {torch.__version__}; device: {gpu}")
        return

    import easy_options as opt
    from easy_engine import Engine
    from easy_models import GENERATION_DEFAULTS
    from easy_server import create_app, serve

    engine = Engine(ROOT)
    default_device, _, _ = engine.devices()
    app = create_app(engine, repo_dir=REPO, token=args.token or None)
    server, thread = serve(app, args.port, args.host)
    print(f"[easy] server ready: http://127.0.0.1:{args.port}/ (cudnn_sdpa={os.environ['IRODORI_SDPA_CUDNN']})", flush=True)

    if opt.read().get("preload_model", True) and not args.no_preload:
        # 前回使ったモデルがあればそれを、なければ標準モデルを先に読み込む
        params = dict(GENERATION_DEFAULTS, model_device=default_device, codec_device=default_device)
        saved = (opt.restore() or {}).get("values", {})
        if saved.get("checkpoint") and saved["checkpoint"] != "__custom__":
            params["checkpoint"] = saved["checkpoint"]
        from easy_models import find
        model = find(params["checkpoint"])
        if model:
            params["model_precision"] = model["precision"]
        threading.Thread(target=engine.preload, args=(params,), name="preload", daemon=True).start()
    try:
        while thread.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
