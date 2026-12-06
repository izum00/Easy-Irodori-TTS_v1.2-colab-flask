"""GPUなしで画面・サーバーの動作を確認するための擬似エンジン（開発用）。"""
import math
import time

import numpy as np


class FakeEngine:
    def __init__(self):
        self.state = dict(status="ready", message="", loaded="fake")
        self.device_name = "Fake GPU (test)"

    def devices(self):
        return "cuda", ["cuda", "cpu"], {"cuda": ["fp32", "bf16", "fp16"], "cpu": ["fp32"]}

    def unload(self):
        self.state.update(status="idle")

    def load(self, source, p, refresh=False):
        return None, False

    def preload(self, p):
        pass

    def synthesize(self, prep, on_step, on_log, on_audio, should_cancel):
        from easy_engine import Cancelled
        sr = 48000
        count = prep.candidates
        for i in range(1, count + 1):
            for step in range(1, 11):
                if should_cancel():
                    raise Cancelled()
                on_step(step, 10)
                time.sleep(0.03)
            t = np.arange(int(sr * 1.5)) / sr
            audio = (0.3 * np.sin(2 * math.pi * (300 + 60 * i) * t)).astype("float32")[None, :]
            seed = (prep.seed or 100) + i - 1
            on_audio(i, seed, audio, sr, [("sample_rf", 0.3)])
        return []
