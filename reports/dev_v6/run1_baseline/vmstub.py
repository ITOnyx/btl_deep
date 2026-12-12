"""Nạp các module logic thuần Python (parser/taxonomy/rewriter) trong VM không có torch,
bằng cách tạo gói giả 'src', 'src.serve', 'src.eval' không chạy __init__ (vốn import torch)."""
import sys, types, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for name in ['src', 'src.serve', 'src.eval']:
    m = types.ModuleType(name); m.__path__ = [str(ROOT / name.replace('.', '/'))]; sys.modules[name] = m
sys.path.insert(0, str(ROOT))
