import json
import os

nb_path = 'notebooks/siglip_vietnamese_ecommerce_colab_ver4_final (1).ipynb'

cells = []

# --- CELL 0: Header Markdown ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# 🚀 ĐÁNH GIÁ & TÌM KIẾM SẢN PHẨM THỜI TRANG TIẾNG VIỆT (TEST-ONLY MODE)\n",
        "### Mô hình: SigLIP ViT-SO400M + FAISS HNSW trên Dữ Liệu Crawl 11 Thương Hiệu Việt Nam\n",
        "\n",
        "> **Chế độ TEST-ONLY:** Không cần huấn luyện, không cần nạp 150.000 ảnh train cũ.\n",
        "> Notebook này chỉ nạp checkpoint `best_model.pt` và tập dữ liệu crawl thực tế để tính toán **Recall@1, Recall@5, Recall@10, mAP**, đo độ trễ và thử nghiệm tìm kiếm trực tiếp!\n",
        "\n",
        "---"
    ]
})

# --- CELL 1: Environment & GPU ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 💻 Bước 1: Kiểm tra GPU & Cài đặt thư viện\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# 1. Kiểm tra cấu hình GPU\n",
        "!nvidia-smi\n",
        "\n",
        "# 2. Cài đặt các thư viện cần thiết\n",
        "!pip install -q transformers==4.46.0 torchvision pillow faiss-gpu-cu12 accelerate pydantic\n",
        "\n",
        "import torch\n",
        "print(f\"\\n✅ PyTorch Version: {torch.__version__}\")\n",
        "print(f\"✅ CUDA Available:   {torch.cuda.is_available()}\")\n",
        "if torch.cuda.is_available():\n",
        "    print(f\"✅ GPU Tên:          {torch.cuda.get_device_name(0)}\")\n",
        "    print(f\"✅ VRAM khả dụng:    {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB\")\n",
        "    torch.backends.cuda.matmul.allow_tf32 = True\n",
        "    torch.backends.cudnn.allow_tf32 = True\n"
    ]
})

# --- CELL 2: Mount Drive & Setup Paths ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 📂 Bước 2: Kết nối Google Drive & Thiết lập thư mục làm việc\n",
        "- Tự động tìm checkpoint `best_model.pt` và dữ liệu crawl trên Drive.\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import os\n",
        "import sys\n",
        "import glob\n",
        "import shutil\n",
        "import time\n",
        "import json\n",
        "\n",
        "# Mount Google Drive nếu đang chạy trên Google Colab\n",
        "try:\n",
        "    from google.colab import drive\n",
        "    drive.mount('/content/drive')\n",
        "    IS_COLAB = True\n",
        "except Exception:\n",
        "    IS_COLAB = False\n",
        "    print(\"ℹ️ Chạy môi trường cục bộ (Non-Colab).\")\n",
        "\n",
        "# Thiết lập thư mục làm việc tốc độ cao trên SSD Colab\n",
        "WORK_DIR = \"/content/ecommerce_eval\" if IS_COLAB else \"./ecommerce_eval\"\n",
        "OUTPUT_DIR = f\"{WORK_DIR}/outputs\"\n",
        "CRAWL_DIR = f\"{WORK_DIR}/crawl_v2\"\n",
        "CRAWL_IMG_DIR = f\"{CRAWL_DIR}/images\"\n",
        "\n",
        "for d in [WORK_DIR, OUTPUT_DIR, CRAWL_DIR, CRAWL_IMG_DIR]:\n",
        "    os.makedirs(d, exist_ok=True)\n",
        "\n",
        "print(f\"✅ Thư mục làm việc: {WORK_DIR}\")\n",
        "print(f\"✅ Thư mục xuất file: {OUTPUT_DIR}\")\n"
    ]
})

# --- CELL 3: Load Crawl Data & Images ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 📦 Bước 3: Đồng bộ dữ liệu Crawl Test & Ảnh từ Google Drive\n",
        "- Tìm tệp `crawl_test.jsonl` và giải nén `crawl_v2_images.zip` vào ổ SSD.\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# 1. Tìm file nhãn crawl_test.jsonl\n",
        "jsonl_candidates = [\n",
        "    \"/content/crawl_test.jsonl\",\n",
        "    \"/content/drive/MyDrive/Hoc_sau_ver4/data/crawl_v2/crawl_test.jsonl\",\n",
        "    \"/content/drive/MyDrive/Hoc_sau_ver4/data/crawl_test.jsonl\",\n",
        "    \"/content/drive/MyDrive/crawl_test.jsonl\",\n",
        "    \"data/crawl_v2/crawl_test.jsonl\",\n",
        "    \"./crawl_test.jsonl\"\n",
        "]\n",
        "CRAWL_JSONL_PATH = next((p for p in jsonl_candidates if os.path.exists(p)), None)\n",
        "\n",
        "if CRAWL_JSONL_PATH:\n",
        "    print(f\"✅ Đã tìm thấy tệp nhãn: {CRAWL_JSONL_PATH}\")\n",
        "else:\n",
        "    print(\"⚠️ Chưa thấy crawl_test.jsonl trên Drive. Bạn có thể tải file lên tab Files của Colab rồi chạy lại ô này!\")\n",
        "\n",
        "# 2. Tìm và giải nén file zip ảnh crawl nếu chưa có trên SSD\n",
        "current_images = glob.glob(f\"{CRAWL_IMG_DIR}/**/*.*\", recursive=True)\n",
        "if len(current_images) < 100:\n",
        "    zip_candidates = glob.glob(\"/content/*crawl*.zip\") + glob.glob(\"/content/drive/MyDrive/**/*crawl*.zip\", recursive=True)\n",
        "    if zip_candidates:\n",
        "        zp = zip_candidates[0]\n",
        "        print(f\"📦 Đang giải nén ảnh từ: {zp}...\")\n",
        "        os.system(f'7z x -y \"{zp}\" -o\"{CRAWL_DIR}\" > /dev/null')\n",
        "        # Nếu zip nén thẳng thư mục images\n",
        "        if os.path.exists(f\"{CRAWL_DIR}/crawl_v2/images\"):\n",
        "            CRAWL_IMG_DIR = f\"{CRAWL_DIR}/crawl_v2/images\"\n",
        "        elif os.path.exists(f\"{CRAWL_DIR}/images\"):\n",
        "            CRAWL_IMG_DIR = f\"{CRAWL_DIR}/images\"\n",
        "        n_extracted = len(glob.glob(f\"{CRAWL_IMG_DIR}/**/*.*\", recursive=True))\n",
        "        print(f\"✅ Đã giải nén thành công {n_extracted:,} ảnh vào: {CRAWL_IMG_DIR}\")\n",
        "    else:\n",
        "        print(\"ℹ️ Chưa tìm thấy file zip ảnh crawl trên Drive. Sẽ dùng ảnh từ thư mục hiện tại nếu có.\")\n",
        "else:\n",
        "    print(f\"✅ Ảnh đã sẵn sàng trên SSD: {len(current_images):,} ảnh.\")\n"
    ]
})

# --- CELL 4: Model Architecture & Load Checkpoint ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🧠 Bước 4: Khởi tạo mô hình & Nạp checkpoint `best_model.pt`\n",
        "- Sử dụng đúng kiến trúc SigLIP ViT-SO400M (vector 1152 chiều, L2-normalized).\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import torch\n",
        "import torch.nn as nn\n",
        "import torch.nn.functional as F\n",
        "from transformers import AutoModel, AutoProcessor\n",
        "\n",
        "DEVICE = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
        "AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16\n",
        "\n",
        "# 1. CIR Combiner\n",
        "class UpgradedAttentionCIRCombiner(nn.Module):\n",
        "    def __init__(self, feature_dim: int = 1152, projection_dim: int = 1024):\n",
        "        super().__init__()\n",
        "        self.text_proj = nn.Sequential(nn.Linear(feature_dim, projection_dim), nn.LayerNorm(projection_dim), nn.GELU())\n",
        "        self.image_proj = nn.Sequential(nn.Linear(feature_dim, projection_dim), nn.LayerNorm(projection_dim), nn.GELU())\n",
        "        self.cross_attention = nn.MultiheadAttention(embed_dim=projection_dim, num_heads=8, batch_first=True)\n",
        "        self.norm_att = nn.LayerNorm(projection_dim)\n",
        "        self.fusion = nn.Sequential(\n",
        "            nn.Linear(projection_dim, projection_dim), nn.GELU(), nn.Dropout(0.1),\n",
        "            nn.Linear(projection_dim, feature_dim), nn.LayerNorm(feature_dim)\n",
        "        )\n",
        "        self.gate = nn.Sequential(nn.Linear(projection_dim * 2, 512), nn.GELU(), nn.Linear(512, 1), nn.Sigmoid())\n",
        "\n",
        "# 2. HighlyEffectiveSigLIP Wrapper\n",
        "class HighlyEffectiveSigLIP(nn.Module):\n",
        "    def __init__(self, model_name: str = \"google/siglip-so400m-patch14-224\", max_length: int = 128, device: str = \"cuda\"):\n",
        "        super().__init__()\n",
        "        print(f\"⏳ Đang tải backbone SigLIP từ HuggingFace: {model_name}...\")\n",
        "        self.device = device\n",
        "        self.processor = AutoProcessor.from_pretrained(model_name)\n",
        "        self.siglip = AutoModel.from_pretrained(model_name)\n",
        "        self.embed_dim = self.siglip.config.text_config.hidden_size if hasattr(self.siglip.config, 'text_config') else 1152\n",
        "        self.max_text_len = max_length\n",
        "        self.cir_combiner = UpgradedAttentionCIRCombiner(feature_dim=self.embed_dim, projection_dim=1024)\n",
        "\n",
        "    def encode_image(self, pixel_values):\n",
        "        feats = self.siglip.get_image_features(pixel_values=pixel_values)\n",
        "        return F.normalize(feats, p=2, dim=-1)\n",
        "\n",
        "    def encode_text(self, input_ids, attention_mask=None):\n",
        "        feats = self.siglip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)\n",
        "        return F.normalize(feats, p=2, dim=-1)\n",
        "\n",
        "# 3. Khởi tạo mô hình\n",
        "model = HighlyEffectiveSigLIP(model_name=\"google/siglip-so400m-patch14-224\", max_length=128, device=DEVICE).to(DEVICE)\n",
        "\n",
        "# 4. Tìm và nạp trọng số checkpoint best_model.pt\n",
        "ckpt_candidates = [\n",
        "    \"/content/best_model.pt\",\n",
        "    \"/content/drive/MyDrive/Hoc_sau_ver4/checkpoints/merged_v1/best_model.pt\",\n",
        "    \"/content/drive/MyDrive/Hoc_sau_ver4/checkpoints/best_model.pt\",\n",
        "    \"/content/drive/MyDrive/best_model.pt\",\n",
        "    \"data/checkpoints_siglip-vit/best_model.pt\",\n",
        "    \"data/checkpoints_siglip-vit-2/best_model.pt\"\n",
        "]\n",
        "best_ckpt_path = next((p for p in ckpt_candidates if os.path.exists(p)), None)\n",
        "\n",
        "if best_ckpt_path:\n",
        "    print(f\"⏳ Đang nạp trọng số checkpoint từ: {best_ckpt_path}...\")\n",
        "    state_dict = torch.load(best_ckpt_path, map_location=DEVICE)\n",
        "    msg = model.load_state_dict(state_dict, strict=False)\n",
        "    print(f\"✅ ĐÃ NẠP XONG CHECKPOINT! Trạng thái khớp trọng số: {msg}\")\n",
        "else:\n",
        "    print(\"⚠️ Không tìm thấy file best_model.pt. Mô hình sẽ chạy với trọng số gốc của SigLIP.\")\n",
        "\n",
        "model.eval()\n"
    ]
})

# --- CELL 5: Dataset & DataLoader ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 📊 Bước 5: Nạp tập dữ liệu Test Crawl & Tạo DataLoader\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from torch.utils.data import Dataset, DataLoader\n",
        "from PIL import Image\n",
        "\n",
        "class CrawlEvaluationDataset(Dataset):\n",
        "    def __init__(self, jsonl_path: str, img_dir: str):\n",
        "        self.img_dir = img_dir\n",
        "        self.samples = []\n",
        "        with open(jsonl_path, \"r\", encoding=\"utf-8\") as f:\n",
        "            for line in f:\n",
        "                if line.strip():\n",
        "                    item = json.loads(line)\n",
        "                    self.samples.append(item)\n",
        "        print(f\"✅ Đã đọc {len(self.samples):,} mẫu từ: {jsonl_path}\")\n",
        "\n",
        "    def __len__(self):\n",
        "        return len(self.samples)\n",
        "\n",
        "    def _find_image(self, raw_path: str, source: str) -> str:\n",
        "        if os.path.exists(raw_path):\n",
        "            return raw_path\n",
        "        fname = os.path.basename(raw_path)\n",
        "        for cand in [self.img_dir, f\"{self.img_dir}/{source}\", f\"/content/crawl_images/{source}\", \"/content/crawl_images\"]:\n",
        "            p = os.path.join(cand, fname)\n",
        "            if os.path.exists(p):\n",
        "                return p\n",
        "        return raw_path\n",
        "\n",
        "    def __getitem__(self, idx: int):\n",
        "        item = self.samples[idx]\n",
        "        img_path = self._find_image(item.get(\"image_path\", \"\"), item.get(\"source\", \"\"))\n",
        "        try:\n",
        "            with Image.open(img_path) as im:\n",
        "                img = im.convert(\"RGB\")\n",
        "        except Exception:\n",
        "            img = Image.new(\"RGB\", (224, 224), color=(240, 240, 240))\n",
        "\n",
        "        title = item.get(\"title_vi\") or item.get(\"title\", \"\")\n",
        "        return {\n",
        "            \"image\": img,\n",
        "            \"text\": title,\n",
        "            \"label_group\": item.get(\"label_group\", f\"group_{idx}\"),\n",
        "            \"product_id\": str(item.get(\"product_id\", idx)),\n",
        "            \"source\": item.get(\"source\", \"crawl\"),\n",
        "            \"category\": item.get(\"category\", \"unknown\"),\n",
        "            \"image_path\": img_path\n",
        "        }\n",
        "\n",
        "def collate_test_fn(batch):\n",
        "    return {\n",
        "        \"images\": [b[\"image\"] for b in batch],\n",
        "        \"texts\": [b[\"text\"] for b in batch],\n",
        "        \"label_groups\": [b[\"label_group\"] for b in batch],\n",
        "        \"product_ids\": [b[\"product_id\"] for b in batch],\n",
        "        \"sources\": [b[\"source\"] for b in batch],\n",
        "        \"categories\": [b[\"category\"] for b in batch],\n",
        "        \"image_paths\": [b[\"image_path\"] for b in batch]\n",
        "    }\n",
        "\n",
        "# Khởi tạo Dataset & DataLoader\n",
        "test_dataset = CrawlEvaluationDataset(CRAWL_JSONL_PATH, CRAWL_IMG_DIR)\n",
        "test_loader = DataLoader(\n",
        "    test_dataset,\n",
        "    batch_size=64,\n",
        "    shuffle=False,\n",
        "    collate_fn=collate_test_fn,\n",
        "    num_workers=2,\n",
        "    pin_memory=True\n",
        ")\n",
        "print(f\"✅ Đã tạo xong DataLoader với {len(test_loader)} batches.\")\n"
    ]
})

# --- CELL 6: Run Full Evaluation (Recall@1, 5, 10, mAP) ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 📈 Bước 6: Chạy đánh giá và tính chỉ số Recall@1, 5, 10 & mAP\n",
        "- Trích xuất vector Text & Ảnh, tính ma trận Cosine Similarity và đo đạc độ chính xác.\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from tqdm.auto import tqdm\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "print(\"🚀 Bắt đầu trích xuất Embeddings (Text & Image) cho tập Crawl Test...\")\n",
        "all_img_embs, all_txt_embs = [], []\n",
        "all_groups, all_sources, all_metadata = [], [], []\n",
        "\n",
        "processor = model.processor\n",
        "\n",
        "with torch.no_grad():\n",
        "    for batch in tqdm(test_loader, desc=\"Extracting Embeddings\"):\n",
        "        inp_img = processor(images=batch[\"images\"], return_tensors=\"pt\").to(DEVICE)\n",
        "        inp_txt = processor(text=batch[\"texts\"], padding=\"max_length\", truncation=True, max_length=128, return_tensors=\"pt\").to(DEVICE)\n",
        "\n",
        "        with torch.amp.autocast(device_type=\"cuda\", dtype=AMP_DTYPE):\n",
        "            img_feats = model.encode_image(inp_img[\"pixel_values\"])\n",
        "            txt_feats = model.encode_text(inp_txt[\"input_ids\"], inp_txt.get(\"attention_mask\"))\n",
        "\n",
        "        all_img_embs.append(img_feats.cpu().float().numpy())\n",
        "        all_txt_embs.append(txt_feats.cpu().float().numpy())\n",
        "        all_groups.extend(batch[\"label_groups\"])\n",
        "        all_sources.extend(batch[\"sources\"])\n",
        "        for i in range(len(batch[\"product_ids\"])):\n",
        "            all_metadata.append({\n",
        "                \"product_id\": batch[\"product_ids\"][i],\n",
        "                \"title\": batch[\"texts\"][i],\n",
        "                \"category\": batch[\"categories\"][i],\n",
        "                \"source\": batch[\"sources\"][i],\n",
        "                \"image_path\": batch[\"image_paths\"][i]\n",
        "            })\n",
        "\n",
        "all_img_embs = np.concatenate(all_img_embs, axis=0)\n",
        "all_txt_embs = np.concatenate(all_txt_embs, axis=0)\n",
        "all_groups = np.array(all_groups)\n",
        "\n",
        "print(f\"✅ Trích xuất xong: {len(all_img_embs):,} Image vectors | {len(all_txt_embs):,} Text vectors\")\n",
        "\n",
        "# ==============================================================================\n",
        "# TÍNH TOÁN RECALL@1, 5, 10 VÀ mAP\n",
        "# ==============================================================================\n",
        "def compute_metrics(query_embeds, gallery_embeds, query_groups, gallery_groups, top_k_list=[1, 5, 10]):\n",
        "    n_queries = len(query_embeds)\n",
        "    recalls = {k: 0.0 for k in top_k_list}\n",
        "    ap_list = []\n",
        "\n",
        "    # Tính theo batch để tránh tràn RAM ma trận lớn\n",
        "    chunk_size = 500\n",
        "    for start_idx in range(0, n_queries, chunk_size):\n",
        "        end_idx = min(start_idx + chunk_size, n_queries)\n",
        "        q_chunk = query_embeds[start_idx:end_idx]\n",
        "        sims = np.dot(q_chunk, gallery_embeds.T)\n",
        "\n",
        "        for i in range(len(q_chunk)):\n",
        "            q_grp = query_groups[start_idx + i]\n",
        "            ranked_indices = np.argsort(-sims[i])\n",
        "            ranked_groups = gallery_groups[ranked_indices]\n",
        "            hits = (ranked_groups == q_grp)\n",
        "\n",
        "            total_positives = np.sum(hits)\n",
        "            if total_positives == 0:\n",
        "                continue\n",
        "\n",
        "            for k in top_k_list:\n",
        "                if np.any(hits[:k]):\n",
        "                    recalls[k] += 1.0\n",
        "\n",
        "            # Average Precision\n",
        "            hit_ranks = np.where(hits)[0]\n",
        "            precisions = np.arange(1, len(hit_ranks) + 1) / (hit_ranks + 1.0)\n",
        "            ap_list.append(np.sum(precisions) / min(total_positives, 50))\n",
        "\n",
        "    metrics = {f\"Recall@{k}\": recalls[k] / n_queries for k in top_k_list}\n",
        "    metrics[\"mAP\"] = np.mean(ap_list) if ap_list else 0.0\n",
        "    return metrics\n",
        "\n",
        "print(\"📊 Đang tính toán các chỉ số Retrieval trên tập Crawl Test...\")\n",
        "eval_metrics = compute_metrics(all_txt_embs, all_img_embs, all_groups, all_groups)\n",
        "\n",
        "print(\"\\n\" + \"=\" * 65)\n",
        "print(\"🏆 KẾT QUẢ ĐÁNH GIÁ CHÍNH THỨC TRÊN TẬP CRAWL (VIỆT NAM):\")\n",
        "print(\"=\" * 65)\n",
        "for k, v in eval_metrics.items():\n",
        "    print(f\"   ▶ {k:<12}: {v:.4f} ({v*100:.2f}%)\")\n",
        "print(\"=\" * 65)\n",
        "\n",
        "# Lưu kết quả ra file JSON\n",
        "with open(f\"{OUTPUT_DIR}/crawl_test_metrics.json\", \"w\", encoding=\"utf-8\") as f:\n",
        "    json.dump({k: round(float(v), 4) for k, v in eval_metrics.items()}, f, indent=2)\n",
        "print(f\"💾 Đã lưu kết quả vào: {OUTPUT_DIR}/crawl_test_metrics.json\")\n",
        "\n",
        "# Vẽ biểu đồ cột trực quan\n",
        "plt.figure(figsize=(8, 4.5))\n",
        "keys = list(eval_metrics.keys())\n",
        "vals = [eval_metrics[k] for k in keys]\n",
        "colors = [\"#3498db\", \"#2ecc71\", \"#e67e22\", \"#e74c3c\"]\n",
        "bars = plt.bar(keys, vals, color=colors[:len(keys)], width=0.5)\n",
        "plt.ylim(0, 1.1)\n",
        "plt.title(\"Hiệu Năng Mô Hình SigLIP ViT-SO400M trên Tập Dữ Liệu Crawl Việt Nam\", fontsize=13, fontweight=\"bold\")\n",
        "plt.ylabel(\"Điểm số (0.0 - 1.0)\", fontsize=11)\n",
        "for bar in bars:\n",
        "    yval = bar.get_height()\n",
        "    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f\"{yval:.4f}\", ha=\"center\", va=\"bottom\", fontweight=\"bold\")\n",
        "plt.grid(axis=\"y\", linestyle=\"--\", alpha=0.5)\n",
        "plt.tight_layout()\n",
        "plt.savefig(f\"{OUTPUT_DIR}/evaluation_chart.png\", dpi=150)\n",
        "plt.show()\n"
    ]
})

# --- CELL 7: Build FAISS HNSW ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## ⚡ Bước 7: Dựng chỉ mục FAISS HNSW Gallery & Đo độ trễ\n",
        "- Lưu chỉ mục `faiss_hnsw_crawl.bin` và đo độ trễ truy vấn (mục tiêu < 200 ms).\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import faiss\n",
        "\n",
        "dim = all_img_embs.shape[1]\n",
        "faiss.normalize_L2(all_img_embs)\n",
        "\n",
        "M = 32\n",
        "efConstruction = 200\n",
        "efSearch = 128\n",
        "\n",
        "print(f\"-> Đang khởi tạo FAISS IndexHNSWFlat (dim={dim}, M={M}, efSearch={efSearch})...\")\n",
        "faiss_index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)\n",
        "faiss_index.hnsw.efConstruction = efConstruction\n",
        "faiss_index.hnsw.efSearch = efSearch\n",
        "\n",
        "t0 = time.perf_counter()\n",
        "faiss_index.add(all_img_embs)\n",
        "t1 = time.perf_counter()\n",
        "print(f\"✅ Đã xây dựng FAISS HNSW Index chứa {faiss_index.ntotal:,} sản phẩm trong {(t1 - t0):.3f}s!\")\n",
        "\n",
        "# Lưu Index và Metadata\n",
        "faiss.write_index(faiss_index, f\"{OUTPUT_DIR}/faiss_hnsw_crawl.bin\")\n",
        "with open(f\"{OUTPUT_DIR}/crawl_metadata.json\", \"w\", encoding=\"utf-8\") as f:\n",
        "    json.dump(all_metadata, f, ensure_ascii=False, indent=2)\n",
        "print(f\"💾 Đã lưu FAISS Index vào: {OUTPUT_DIR}/faiss_hnsw_crawl.bin\")\n",
        "\n",
        "# ==============================================================================\n",
        "# ĐO ĐỘ TRỄ TRUY VẤN (SLA < 200ms)\n",
        "# ==============================================================================\n",
        "latencies = []\n",
        "test_queries_sample = all_txt_embs[:200]\n",
        "\n",
        "# Warmup\n",
        "for i in range(10):\n",
        "    faiss_index.search(test_queries_sample[i:i+1], 10)\n",
        "\n",
        "for i in range(len(test_queries_sample)):\n",
        "    t_start = time.perf_counter()\n",
        "    faiss_index.search(test_queries_sample[i:i+1], 10)\n",
        "    t_end = time.perf_counter()\n",
        "    latencies.append((t_end - t_start) * 1000.0) # miliseconds\n",
        "\n",
        "p50 = np.percentile(latencies, 50)\n",
        "p95 = np.percentile(latencies, 95)\n",
        "p99 = np.percentile(latencies, 99)\n",
        "\n",
        "print(\"\\n\" + \"=\" * 65)\n",
        "print(\"⏱️ ĐO ĐẠC ĐỘ TRỄ TÌM KIẾM FAISS HNSW (200 TRUY VẤN):\")\n",
        "print(\"=\" * 65)\n",
        "print(f\"   • Độ trễ trung vị (p50): {p50:.2f} ms\")\n",
        "print(f\"   • Độ trễ p95           : {p95:.2f} ms (Chuẩn cam kết < 200 ms: {'✅ ĐẠT' if p95 < 200 else '❌ CHƯA ĐẠT'})\")\n",
        "print(f\"   • Độ trễ p99           : {p99:.2f} ms\")\n",
        "print(\"=\" * 65)\n"
    ]
})

# --- CELL 8: Interactive Search Demo ---
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "## 🔍 Bước 8: Thử nghiệm Tìm kiếm Tương tác Trực tiếp (Live Demo)\n",
        "- Nhập câu mô tả tiếng Việt bất kỳ để tìm kiếm Top-10 sản phẩm từ 11 thương hiệu Việt Nam!\n"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from IPython.display import display\n",
        "\n",
        "def search_vietnamese_products(query_text: str, top_k: int = 5, show_image: bool = True):\n",
        "    \"\"\"Tìm kiếm sản phẩm bằng text tiếng Việt trên Gallery Crawl.\"\"\"\n",
        "    model.eval()\n",
        "    with torch.no_grad():\n",
        "        inp = processor(text=[query_text], padding=\"max_length\", truncation=True, max_length=128, return_tensors=\"pt\").to(DEVICE)\n",
        "        with torch.amp.autocast(device_type=\"cuda\", dtype=AMP_DTYPE):\n",
        "            txt_vec = model.encode_text(inp[\"input_ids\"], inp.get(\"attention_mask\")).cpu().float().numpy()\n",
        "        \n",
        "        scores, indices = faiss_index.search(txt_vec, top_k)\n",
        "\n",
        "    print(\"=\" * 80)\n",
        "    print(f\"🔍 KẾT QUẢ TÌM KIẾM CHO TRUY VẤN: '{query_text}'\")\n",
        "    print(\"=\" * 80)\n",
        "\n",
        "    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):\n",
        "        if idx >= len(all_metadata):\n",
        "            continue\n",
        "        item = all_metadata[idx]\n",
        "        print(f\"[{rank:02d}] Độ tương đồng: {score:.4f} | Thương hiệu: {item.get('source').upper()} | Danh mục: {item.get('category')}\")\n",
        "        print(f\"     Sản phẩm: {item.get('title')}\")\n",
        "        print(f\"     Đường dẫn: {item.get('image_path')}\")\n",
        "        \n",
        "        # Hiển thị ảnh nếu tồn tại\n",
        "        if show_image and os.path.exists(item.get(\"image_path\", \"\")):\n",
        "            try:\n",
        "                im = Image.open(item[\"image_path\"]).resize((150, 150))\n",
        "                display(im)\n",
        "            except Exception:\n",
        "                pass\n",
        "        print(\"-\" * 80)\n",
        "\n",
        "# Thử nghiệm một số truy vấn thực tế:\n",
        "search_vietnamese_products(\"áo thun nam màu đen thoáng mát\", top_k=3)\n",
        "search_vietnamese_products(\"giày thể thao trắng nữ\", top_k=3)\n",
        "search_vietnamese_products(\"vali du lịch kéo\", top_k=3)\n"
    ]
})

output_nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "gpuType": "T4",
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(output_nb, f, ensure_ascii=False, indent=1)

print(f'Successfully built test-only notebook with {len(cells)} cells at {nb_path}!')
