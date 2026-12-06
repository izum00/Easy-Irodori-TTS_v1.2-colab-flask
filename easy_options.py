"""設定（config/settings.json）と書き出し・整理。Gradio版と同じ設定ファイルを使います。"""
import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from easy_models import MF, NOT_REMEMBERED  # noqa: F401  (MF は他モジュールから参照されます)

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
DEFAULTS = dict(theme='system', restore_input=False, unload_after=False, auto_export=True, custom_output=False,
                output_dir='', custom_pattern=False, pattern='$連番$_$日付$', txt=False,
                # v1.2 Flask版で追加
                preload_model=True, wav_format='pcm24')
WAV_FORMATS = ('pcm24', 'pcm16', 'float32')


def read():
    path = ROOT / 'config/settings.json'
    result = dict(DEFAULTS)
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding='utf-8-sig'))
            if isinstance(loaded, dict):
                result.update(loaded)
        except ValueError:
            pass  # 壊れている場合は初期値で動かす（元のファイルは変更しない）
    return result


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(values):
    with LOCK:
        result = read()
        for key in DEFAULTS:
            if key in values:
                if isinstance(DEFAULTS[key], bool) and not isinstance(values[key], bool):
                    raise ValueError('設定値が不正です。')
                result[key] = values[key]
        if result['theme'] not in ('light', 'dark', 'system'):
            raise ValueError('配色が不正です。')
        if result['wav_format'] not in WAV_FORMATS:
            raise ValueError('WAVの形式が不正です。')
        if not isinstance(result['output_dir'], str) or not isinstance(result['pattern'], str):
            raise ValueError('設定値が不正です。')
        if result['custom_output'] and not Path(result['output_dir']).is_absolute():
            raise ValueError('保存先は / から始まるフルパスで指定してください。')
        if not str(result['pattern']).strip():
            raise ValueError('ファイル名を指定してください。')
        atomic(ROOT / 'config/settings.json', result)
    return '設定を保存しました。（Colabのセッションが終了すると、保存先がDriveでない限り設定とファイルは消えます）'


def restore():
    p = ROOT / 'config/previous_input.json'
    if read()['restore_input'] and p.exists():
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except ValueError:
            return {}
    return {}


INPUT_LOCK = threading.Lock()


def remember(mode, enabled, speed, params, revision=0):
    values = {k: v for k, v in params.items() if k not in NOT_REMEMBERED}
    with INPUT_LOCK:
        path = ROOT / 'config/previous_input.json'
        try:
            old = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        except ValueError:
            old = {}
        if revision and old.get('revision', 0) >= revision:
            return
        atomic(path, dict(mode=mode, enabled=enabled, speed=speed, values=values, revision=revision))


def preview_filename(custom, pattern):
    from easy_export import filename
    return filename(dict(custom_pattern=custom, pattern=pattern), dict(text='こんにちは'), dict(name=''), 1,
                    datetime.now().strftime('%Y%m%d_%H%M%S')) + '.wav'


def export_one(path, settings, text, ordinal, date):
    """1つの音声を保存先へ書き出す。戻り値は (保存したパス or None, メッセージ)。"""
    from easy_export import export_audio
    if not settings['auto_export']:
        return None, ''
    try:
        result = export_audio(ROOT, path, settings, dict(text=text), dict(name=''), ordinal, date)
    except Exception as exc:  # 保存先の不具合で生成結果は失われないようにする
        return None, '自動保存に失敗しました。ダウンロードで保存してください：' + str(exc)
    return result.get('wav'), result.get('error') or ''


def cleanup_preview():
    from easy_cleanup import inventory
    records, stamp = inventory(SimpleNamespace(root=ROOT, voices=[]))
    text = f"対象：{len(records)}件 / {sum(x['size'] for x in records) / 1024 / 1024:.1f} MB\n" + '\n'.join(
        x['name'] for x in records)
    return text, stamp, bool(records)


def cleanup(stamp):
    from easy_cleanup import recycle
    count = recycle(SimpleNamespace(root=ROOT, voices=[]), stamp)
    return f'{count}件を削除しました。'
