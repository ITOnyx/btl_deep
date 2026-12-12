"""Chuyển hai bộ mã hóa SigLIP2 (ảnh, văn bản) của checkpoint đang dùng sang TensorRT FP16 và kiểm tra.

Các bước:
  1. Nạp checkpoint theo config.yaml (Hash Guard), xuất ONNX từng nhánh ở FP16 trên GPU -> data/trt/*.onnx
  2. Dựng engine TensorRT -> data/trt/*.plan (batch động 1..MAX_BATCH). TensorRT 11 chỉ còn mạng
     "strongly typed": độ chính xác lấy theo kiểu dữ liệu trong ONNX, nên ONNX được xuất sẵn ở FP16.
  3. So sánh với PyTorch FP16 trên GPU: cosine giữa vector, độ trễ 1 truy vấn (p50/p95), và
     độ trùng top-10 trên chỉ mục của kho đang dùng (vector kho giữ nguyên, chỉ đổi cách mã hóa truy vấn).
Kết quả ghi ra reports/trt/siglip2_trt_check.json.

Chạy: .venv_siglip2/Scripts/python.exe scripts/trt/build_siglip2_trt.py [--skip-export] [--skip-build]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.model.siglip_model import load_siglip_model, _pooled  # noqa: E402
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402

OUT = ROOT / "data" / "trt"
REPORT = ROOT / "reports" / "trt" / "siglip2_trt_check.json"
MAX_BATCH = 8


class VisionTower(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, pixel_values):
        return F.normalize(_pooled(self.m.siglip.vision_model(pixel_values=pixel_values), "vision"), p=2, dim=-1)


class TextTower(torch.nn.Module):
    def __init__(self, m, use_mask: bool):
        super().__init__(); self.m = m; self.use_mask = use_mask

    def forward(self, input_ids, attention_mask=None):
        out = self.m.siglip.text_model(input_ids=input_ids,
                                       attention_mask=attention_mask if self.use_mask else None)
        return F.normalize(_pooled(out, "text"), p=2, dim=-1)


def load_cfg():
    import yaml
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


def sample_inputs(pre: SigLIPPreprocessor):
    img = pre.preprocess_single_image(_any_image(), device="cpu", half_precision=False)
    txt = pre.preprocess_single_text("áo sơ mi nam màu xanh", device="cpu")
    return img, txt


def _any_image():
    from PIL import Image
    return Image.new("RGB", (300, 400), (120, 80, 40))


def export_onnx(cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_siglip_model(cfg["paths"]["checkpoint_file"], cfg["checkpoint"]["checkpoint_hash"],
                              device="cuda", fp16=True)
    pre = SigLIPPreprocessor(device="cuda")
    img, txt = sample_inputs(pre)
    img = img.cuda().half(); txt = {k: v.cuda() for k, v in txt.items()}
    use_mask = "attention_mask" in txt
    with torch.no_grad():
        torch.onnx.export(VisionTower(model).eval(), (img,), OUT / "siglip2_vision.onnx",
                          input_names=["pixel_values"], output_names=["embedding"],
                          dynamic_axes={"pixel_values": {0: "b"}, "embedding": {0: "b"}}, opset_version=17)
        names = ["input_ids"] + (["attention_mask"] if use_mask else [])
        args = tuple(txt[n] for n in names)
        torch.onnx.export(TextTower(model, use_mask).eval(), args, OUT / "siglip2_text.onnx",
                          input_names=names, output_names=["embedding"],
                          dynamic_axes={**{n: {0: "b"} for n in names}, "embedding": {0: "b"}}, opset_version=17)
    meta = {"image_shape": list(img.shape[1:]), "text_len": int(txt["input_ids"].shape[1]),
            "text_inputs": names, "max_batch": MAX_BATCH,
            "checkpoint_hash": cfg["checkpoint"]["checkpoint_hash"], "model_name": cfg["checkpoint"]["model_name"]}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model; gc.collect(); torch.cuda.empty_cache()
    print("ONNX xong:", meta)


def build_engine(onnx_path: Path, plan_path: Path, shapes: dict):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    # đọc vào bộ nhớ: parse_from_file của TensorRT không mở được đường dẫn có ký tự Unicode (ví dụ "Kì 7")
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    conf = builder.create_builder_config()
    conf.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    prof = builder.create_optimization_profile()
    for name, tail in shapes.items():
        prof.set_shape(name, (1, *tail), (1, *tail), (MAX_BATCH, *tail))
    conf.add_optimization_profile(prof)
    t0 = time.time()
    blob = builder.build_serialized_network(net, conf)
    if blob is None:
        raise RuntimeError(f"Dựng engine thất bại: {onnx_path.name}")
    plan_path.write_bytes(bytes(blob))
    print(f"Engine {plan_path.name}: {plan_path.stat().st_size/2**20:.0f} MB, {time.time()-t0:.0f} s")


class TRTEncoder:
    """Chạy một engine TensorRT với tensor torch trên GPU (không cần pycuda)."""

    def __init__(self, plan_path: Path):
        import tensorrt as trt
        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = rt.deserialize_cuda_engine(plan_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.inputs = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                       if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        self.stream = torch.cuda.Stream()

    def __call__(self, **feeds) -> torch.Tensor:
        b = None
        keep = []
        for n in self.inputs:
            t = feeds[n].contiguous().cuda()
            t = t.to(self._torch_dtype(n))
            keep.append(t); b = t.shape[0]
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())
        out = torch.empty((b, 1152), dtype=self._torch_dtype("embedding"), device="cuda")
        self.ctx.set_tensor_address("embedding", out.data_ptr())
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return out.float()

    def _torch_dtype(self, name):
        t = self.trt
        return {t.float16: torch.float16, t.float32: torch.float32, t.int32: torch.int32,
                t.int64: torch.int64}[self.engine.get_tensor_dtype(name)]


def timeit(fn, n=50, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}


def check(cfg, n_text=300, n_img=100):
    """GPU 4 GB không chứa nổi cùng lúc mô hình PyTorch và hai engine: chạy lần lượt từng phía rồi so sánh."""
    from PIL import Image
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    pre = SigLIPPreprocessor(device="cpu")

    # câu truy vấn và ảnh: bộ crawl đầu tiên (tập dev) cùng kho của nó
    qs = json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))
    qs = qs if isinstance(qs, list) else qs.get("queries", [])
    texts = [q["query"] if isinstance(q, dict) else str(q) for q in qs][:n_text]
    index_dir = ROOT / "index" / "crawl_v2_dev_gallery_siglip2"  # kho dựng bằng đúng checkpoint đang dùng
    id_map = json.load(open(index_dir / "id_map.json", encoding="utf-8"))
    gal = torch.from_numpy(np.load(index_dir / "image_embeddings.npy").astype(np.float32))
    random.seed(0)
    imgs = [ROOT / r["path"] for r in random.sample(id_map, min(n_img, len(id_map))) if (ROOT / r["path"]).exists()]
    t_in = [pre.preprocess_single_text(t, device="cpu") for t in texts]
    i_in = [pre.preprocess_single_image(Image.open(p).convert("RGB"), device="cpu", half_precision=True) for p in imgs]

    def run(enc_text, enc_img):
        with torch.no_grad():
            T = torch.cat([enc_text({k: v.cuda() for k, v in x.items()}).float().cpu() for x in t_in])
            I = torch.cat([enc_img(x.cuda()).float().cpu() for x in i_in])
            x0, p0 = {k: v.cuda() for k, v in t_in[0].items()}, i_in[0].cuda()
            lat = {"text": timeit(lambda: enc_text(x0)), "image": timeit(lambda: enc_img(p0))}
        return T, I, lat

    model = load_siglip_model(cfg["paths"]["checkpoint_file"], cfg["checkpoint"]["checkpoint_hash"], device="cuda", fp16=True)
    T0, I0, lat_pt = run(lambda x: model.encode_text(input_ids=x["input_ids"], attention_mask=x.get("attention_mask")),
                         model.encode_image)
    del model; gc.collect(); torch.cuda.empty_cache()

    txt = TRTEncoder(OUT / "siglip2_text.plan")
    T1 = torch.cat([txt(**{n: x[n] for n in meta["text_inputs"]}).cpu() for x in t_in])
    x0 = {n: t_in[0][n].cuda() for n in meta["text_inputs"]}
    lat_t = timeit(lambda: txt(**x0))
    del txt; gc.collect(); torch.cuda.empty_cache()
    vis = TRTEncoder(OUT / "siglip2_vision.plan")
    I1 = torch.cat([vis(pixel_values=x).cpu() for x in i_in])
    p0 = i_in[0].cuda()
    lat_i = timeit(lambda: vis(pixel_values=p0))
    del vis

    def overlap(A, B):
        ta, tb = (A @ gal.T).topk(10).indices, (B @ gal.T).topk(10).indices
        return [len(set(a.tolist()) & set(b.tolist())) / 10 for a, b in zip(ta, tb)]

    s = lambda v: {"n": len(v), "mean": round(float(np.mean(v)), 5), "min": round(float(np.min(v)), 5)}
    rep = {"gpu": torch.cuda.get_device_name(0), "gallery": index_dir.name,
           "cosine_text": s((T0 * T1).sum(1).tolist()), "cosine_image": s((I0 * I1).sum(1).tolist()),
           "top10_overlap_text": s(overlap(T0, T1)), "top10_overlap_image": s(overlap(I0, I1)),
           "latency_1_query": {"text_pytorch_fp16": lat_pt["text"], "text_tensorrt": lat_t,
                               "image_pytorch_fp16": lat_pt["image"], "image_tensorrt": lat_i},
           "engine_mb": {p.name: round(p.stat().st_size / 2**20) for p in OUT.glob("*.plan")}}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    if not a.skip_export:
        export_onnx(cfg)
    if not a.skip_build:
        meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
        build_engine(OUT / "siglip2_vision.onnx", OUT / "siglip2_vision.plan", {"pixel_values": tuple(meta["image_shape"])})
        build_engine(OUT / "siglip2_text.onnx", OUT / "siglip2_text.plan",
                     {n: (meta["text_len"],) for n in meta["text_inputs"]})
    check(cfg)


if __name__ == "__main__":
    main()
