"""選択できるモデルと、画面の初期値。Gradio版と同じ設定名を使います。"""
from __future__ import annotations

BASE = "Aratako/Irodori-TTS-v4.1-Small"
ANIME = "phasefield-audio/Irodori-TTS-v4.1-Anime"
MF = "Aratako/Irodori-TTS-v4.1-Small-MF"
LARGE = "Aratako/Irodori-TTS-v4-Large"
LARGE_Q8 = "Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only"
CUSTOM = "__custom__"

MODELS = [
    dict(id=BASE, label="ベース（標準モデル）", mf=False, steps=40, precision="fp32",
         note="ベースは標準、Animeはアニメ調の派生モデルです。"),
    dict(id=ANIME, label="Anime（派生版のアニメ声強化モデル）", mf=False, steps=40, precision="fp32",
         note="第三者が追加学習した派生モデルです。声の説明や絵文字の効き方が標準と異なる場合があります。"),
    dict(id=MF, label="MF（標準モデルの高速版）", mf=True, steps=4, precision="fp32",
         note="4ステップで生成する蒸留版です。反映度の設定は使われません。"),
    dict(id=LARGE, label="Large（大型版・L4/A100向け）", mf=False, steps=40, precision="fp32",
         note="約3.29Bの大型版です。重みだけで約13GBあり、T4ではメモリ不足になります。"
              "Gemma利用規約と禁止用途ポリシーが適用されます。",
         license="gemma"),
    dict(id=LARGE_Q8, label="Large 量子化 int8（bf16・省メモリ）", mf=False, steps=40, precision="bf16",
         note="Largeの省メモリ版です（約3.7GB）。計算精度はbf16で使います。torchaoが必要です。"
              "Gemma利用規約と禁止用途ポリシーが適用されます。",
         license="gemma"),
    dict(id=CUSTOM, label="その他（HFのリポジトリ名 / ファイルのパスを指定）", mf=False, steps=40, precision="fp32",
         note="例：Aratako/Irodori-TTS-v4.1-Small-Quantized/<サブフォルダ> や /content/drive/MyDrive/…/model.safetensors"),
]

MODES = [("言葉で声を作る（ボイスデザイン）", "design"),
         ("お手本の声に似せる（ボイスクローン）", "clone"),
         ("お手本の声＋話し方を指定", "both"),
         ("文章だけでおまかせ", "auto")]

CAPTION_PRESETS = ["落ち着いた女性の声で、やわらかく丁寧に話す。",
                   "明るく元気な声で、楽しそうに話す女性。",
                   "低めの男性の声で、ゆっくり穏やかに話す。"]

# Gradio版の _run_generation と同じ引数名（保存済みの設定をそのまま引き継げます）。
GENERATION_DEFAULTS = dict(
    checkpoint=BASE, model_device="cuda", model_precision="fp32", codec_device="cuda", codec_precision="fp32",
    text="", caption="", num_steps=40, num_candidates=1, seed_raw="", seconds_raw="", duration_scale=1.0,
    t_schedule_mode="linear", sway_coeff=-1.0, cfg_guidance_mode="independent",
    cfg_scale_text=3.0, cfg_scale_caption=4.0, cfg_scale_speaker=5.0, cfg_scale_raw="", cfg_min_t=0.5, cfg_max_t=1.0,
    context_kv_cache=True, speaker_kv_scale_raw="", max_text_len_raw="", max_caption_len_raw="",
    truncation_factor_raw="", rescale_k_raw="", rescale_sigma_raw="", lora_adapter_raw="",
    # v1.2 Flask版で追加した項目
    custom_checkpoint="", sequential=True, length_check=False,
)

# 保存・復元から除く項目（Gradio版と同じ）
NOT_REMEMBERED = {"ref_wavs", "lora_adapter_raw", "model_device", "codec_device", "model_precision", "codec_precision"}

MAX_CANDIDATES = 32


def find(model_id):
    for item in MODELS:
        if item["id"] == model_id:
            return item
    return None
