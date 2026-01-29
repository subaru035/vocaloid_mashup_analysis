# series/__init__.py
"""
Series plugin loader.
enabled_series の名前配列に基づき、シリーズモジュールを import して返す。
"""
from importlib import import_module

def load_series_modules(enabled_names):
    mods = []
    for name in enabled_names:
        mod = import_module(f"core.series.{name}")
        # 名前と必須関数の存在チェック（最低限）
        if not hasattr(mod, "NAME"): raise ImportError(f"{name}: NAME missing")
        for fn in ("extract", "pair_metrics", "add_series_similarity"):
            if not hasattr(mod, fn):
                raise ImportError(f"{name}: {fn}() missing")
        mods.append(mod)
    return mods