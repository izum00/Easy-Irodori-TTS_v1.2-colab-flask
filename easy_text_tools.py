"""絵文字パレットの読み込みと分類（Gradioに依存しません）。

本家の irodori_tts/gradio_emoji_palette.py は先頭で gradio を読み込むため、
ファイルを構文解析して EMOJI_PALETTE_ITEMS の中身だけを取り出します。
本家側で絵文字が増えても、自動で「その他」に表示されます。
"""
from __future__ import annotations

import ast
from pathlib import Path

EMOJI_CATEGORIES = (
    ("ポジティブ", "楽しげ 笑い 喜び 優しく 安堵 得意げ 力強く".split()),
    ("ネガティブ", "泣き声 怒り 心配 慌てる 震え声 苦しげ 悲鳴 呆れ 舌打ち".split()),
    ("その他の感情", "驚き 疑問 照れ からかう 懇願 眠そう 酔う".split()),
    ("話し方・演出", "囁き 早口 ゆっくり 勢いよく 朗読 間 エコー 電話越し 相槌 寝言 口を塞ぐ".split()),
    ("息・口などの音", "吐息 息切れ 息をのむ あくび 喘ぎ 咳・鼻 リップノイズ 舐める音 飲み込む 嗅ぐ音 鼻歌".split()),
)


def load_emoji_items(repo_dir):
    """[{emoji,label,description}, ...] を返す。読めない場合は空のリスト。"""
    path = Path(repo_dir) / "irodori_tts" / "gradio_emoji_palette.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        if "EMOJI_PALETTE_ITEMS" not in targets or node.value is None:
            continue
        items = []
        for call in getattr(node.value, "elts", []):
            if isinstance(call, ast.Call) and len(call.args) >= 2:
                try:
                    values = [ast.literal_eval(arg) for arg in call.args[:3]]
                except ValueError:
                    continue
                values += [""] * (3 - len(values))
                items.append(dict(emoji=values[0], label=values[1], description=values[2]))
        return items
    return []


def grouped_emojis(items):
    by_label = {item["label"]: item for item in items}
    used = set()
    groups = []
    for title, labels in EMOJI_CATEGORIES:
        group = [by_label[label] for label in labels if label in by_label and label not in used]
        used.update(item["label"] for item in group)
        if group:
            groups.append(dict(title=title, items=group))
    remaining = [item for item in items if item["label"] not in used]
    if remaining:
        groups.append(dict(title="その他", items=remaining))
    return groups
