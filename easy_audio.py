"""WAVの書き出しと、声の高さを保った話速変更。再生音量は保存する音声に影響しません。"""
import math
from pathlib import Path
import shutil
import subprocess
import uuid

WAV_FORMATS = {
    # 設定値: (soundfile のsubtype, ffmpeg のコーデック, 説明)
    "pcm24": ("PCM_24", "pcm_s24le", "24bit（標準・高音質で軽め）"),
    "pcm16": ("PCM_16", "pcm_s16le", "16bit（さらに軽い・一般的な音質）"),
    "float32": ("FLOAT", "pcm_f32le", "32bit浮動小数点（本家と同じ・容量が大きい）"),
}


def write_wav(path, audio, sample_rate, wav_format="pcm24"):
    """torch.Tensor (C,T) または (T,) をWAVで保存する。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    subtype = WAV_FORMATS.get(wav_format, WAV_FORMATS["pcm24"])[0]
    try:
        import numpy as np
        import soundfile as sf
        if hasattr(audio, "detach"):
            data = audio.detach().to(device="cpu").float().numpy()
        else:
            data = np.asarray(audio, dtype="float32")
        if data.ndim == 2:
            data = data[0] if data.shape[0] == 1 else data.T
        # 整数形式に変換するとき、範囲外の値で音が割れないようにそろえる
        if subtype != "FLOAT":
            data = np.clip(data, -1.0, 1.0)
        sf.write(str(path), data, int(sample_rate), subtype=subtype)
    except ImportError:
        from irodori_tts.inference_runtime import save_wav
        save_wav(path, audio.float(), sample_rate)
    return path


def change_speed(source, speed, wav_format="pcm24"):
    speed = float(speed)
    if not math.isfinite(speed) or not 0.75 <= speed <= 1.5:
        raise ValueError("話速は0.75～1.50倍で指定してください。")
    if speed == 1.0:
        return source
    source = Path(source).resolve()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg が見つかりません。")
    codec = WAV_FORMATS.get(wav_format, WAV_FORMATS["pcm24"])[1]
    target = source.with_name(f"{source.stem}_speed_{speed:.2f}_{uuid.uuid4().hex[:8]}.wav")
    partial = target.with_suffix(".partial.wav")
    try:
        # atempo preserves pitch and does not apply playback gain or normalization.
        subprocess.run(
            [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
             "-i", str(source), "-map", "0:a:0", "-af", f"atempo={speed:.4f}",
             "-c:a", codec, "-f", "wav", str(partial)],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300,
        )
        partial.replace(target)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"話速の変更に失敗しました: {exc.stderr}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return str(target)
