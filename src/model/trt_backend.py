"""Chạy hai bộ mã hóa SigLIP2 bằng engine TensorRT thay cho PyTorch khi phục vụ ứng dụng.

GPU 4 GB không chứa được cùng lúc mô hình PyTorch (~2,3 GB) và hai engine (~2,2 GB), nên khi bật TensorRT:
  - checkpoint vẫn được nạp và kiểm Hash Guard như cũ, nhưng nạp trên CPU;
  - chỉ bộ trộn ảnh – văn bản của CIR (cir_combiner) được đưa lên GPU; hai tháp ảnh/văn bản bị bỏ;
  - model.encode_image / model.encode_text được thay bằng engine, cùng chữ ký và cùng kiểu trả về (FP16, L2-normalized),
    nên mọi chỗ gọi trong app và src/serve không phải sửa.
Engine dựng bằng scripts/trt/build_siglip2_trt.py; data/trt/meta.json ghi hash checkpoint đã dùng để dựng.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

TRT_DIR = Path(__file__).resolve().parents[2] / "data" / "trt"


class TRTEncoder:
    """Một engine TensorRT, nhận/trả tensor torch trên GPU, tự chia lô theo batch tối đa của engine."""

    def __init__(self, plan_path: Path, max_batch: int):
        import tensorrt as trt
        self.trt = trt
        self.max_batch = max_batch
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = rt.deserialize_cuda_engine(plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Không nạp được engine {plan_path.name} (thiếu VRAM hoặc khác phiên bản TensorRT)")
        self.ctx = self.engine.create_execution_context()
        if self.ctx is None:
            raise RuntimeError(f"Không tạo được execution context cho {plan_path.name} (thiếu VRAM)")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.stream = torch.cuda.Stream()

    def _dtype(self, name):
        t = self.trt
        return {t.float16: torch.float16, t.float32: torch.float32, t.int32: torch.int32,
                t.int64: torch.int64}[self.engine.get_tensor_dtype(name)]

    def _run(self, feeds):
        keep, b = [], 0
        for n in self.inputs:
            x = feeds[n].to(device="cuda", dtype=self._dtype(n)).contiguous()
            keep.append(x); b = x.shape[0]
            self.ctx.set_input_shape(n, tuple(x.shape))
            self.ctx.set_tensor_address(n, x.data_ptr())
        out = torch.empty((b, 1152), dtype=self._dtype("embedding"), device="cuda")
        self.ctx.set_tensor_address("embedding", out.data_ptr())
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return out

    def __call__(self, **feeds) -> torch.Tensor:
        n = next(iter(feeds.values())).shape[0]
        if n <= self.max_batch:
            return self._run(feeds)
        return torch.cat([self._run({k: v[i:i + self.max_batch] for k, v in feeds.items()})
                          for i in range(0, n, self.max_batch)])


def engines_available(expected_hash: Optional[str], trt_dir: Path = TRT_DIR) -> Optional[str]:
    """None nếu dùng được engine; ngược lại trả lý do (để ghi log và quay về PyTorch)."""
    try:
        import tensorrt  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"chưa cài tensorrt ({type(e).__name__})"
    if not torch.cuda.is_available():
        return "không có GPU CUDA"
    meta_p = trt_dir / "meta.json"
    if not meta_p.exists() or not all((trt_dir / f).exists() for f in ("siglip2_vision.plan", "siglip2_text.plan")):
        return f"thiếu engine trong {trt_dir}"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if expected_hash and meta.get("checkpoint_hash") != expected_hash:
        return "engine dựng từ checkpoint khác (hash lệch), cần chạy lại scripts/trt/build_siglip2_trt.py"
    return None


def attach_tensorrt(model, trt_dir: Path = TRT_DIR):
    """Thay hai tháp mã hóa của model (đang ở CPU) bằng engine TensorRT; đưa cir_combiner lên GPU (FP16)."""
    meta = json.loads((trt_dir / "meta.json").read_text(encoding="utf-8"))
    mb = int(meta.get("max_batch", 8))
    text_inputs = list(meta["text_inputs"])
    model.siglip = None  # bỏ hai tháp PyTorch khỏi bộ nhớ
    gc.collect()
    model.cir_combiner.half().cuda().eval()
    vis = TRTEncoder(trt_dir / "siglip2_vision.plan", mb)
    txt = TRTEncoder(trt_dir / "siglip2_text.plan", mb)

    def encode_image(pixel_values: torch.Tensor) -> torch.Tensor:
        return vis(pixel_values=pixel_values).half()

    def encode_text(input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        feeds = {"input_ids": input_ids}
        if "attention_mask" in text_inputs:
            feeds["attention_mask"] = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        return txt(**feeds).half()

    model.encode_image = encode_image
    model.encode_text = encode_text
    model.backend = "tensorrt"
    model._trt_engines = (vis, txt)
    logger.info("SigLIP2 chạy bằng TensorRT (%s)", trt_dir)
    return model
