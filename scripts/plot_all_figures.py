import json
import os
import shutil
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#d0d0d0'
plt.rcParams['axes.linewidth'] = 0.8

# Load data
train_history_path = r'd:\Download\train_history.json'
test_metrics_path = r'd:\Download\test_metrics.json'

with open(train_history_path, 'r', encoding='utf-8') as f:
    train_history = json.load(f)

with open(test_metrics_path, 'r', encoding='utf-8') as f:
    test_metrics = json.load(f)

# Output directories
out_dirs = [
    r'd:\Kì 7\Hoc_sau_ver4\reports\figures',
    r'd:\Download',
    r'C:\Users\nguye\.gemini\antigravity\brain\55c95161-42b0-41cc-82a0-374f2880888a'
]

def save_fig_all(fig, filename):
    for d in out_dirs:
        try:
            os.makedirs(d, exist_ok=True)
            target = os.path.join(d, filename)
            fig.savefig(target, dpi=300, bbox_inches='tight')
            print(f"Saved: {target}")
        except Exception as e:
            print(f"Error saving to {d}: {e}")

# ==========================================
# 1. BIỂU ĐỒ 1: ĐƯỜNG CONG HUẤN LUYỆN (LOSS & METRICS)
# ==========================================
def plot_training_metrics():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    epochs = train_history["epoch"]

    # Đồ thị 1: Train Loss vs Val Loss
    axes[0].plot(epochs, train_history["train_loss"], 'o-', color='#1f77b4', linewidth=2.2, markersize=5, label='Train Loss')
    axes[0].plot(epochs, train_history["val_loss"], 's--', color='#d62728', linewidth=2.2, markersize=5, label='Val Loss')
    axes[0].set_title('Đường Cong Hàm Mất Mát (Loss Curves)', fontsize=14, fontweight='bold', pad=12)
    axes[0].set_xlabel('Epoch', fontsize=12, labelpad=8)
    axes[0].set_ylabel('Loss', fontsize=12, labelpad=8)
    axes[0].legend(fontsize=12, loc='upper right')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].set_xlim(0, 60)

    # Đồ thị 2: Validation Retrieval Metrics
    axes[1].plot(epochs, train_history["val_r1"], 'o-', color='#2ca02c', linewidth=2, markersize=5, label='Recall@1 (%)')
    axes[1].plot(epochs, train_history["val_r5"], '^-', color='#ff7f0e', linewidth=2, markersize=5, label='Recall@5 (%)')
    axes[1].plot(epochs, train_history["val_r10"], 'd-', color='#9467bd', linewidth=2.2, markersize=5, label='Recall@10 (%)')
    axes[1].plot(epochs, [m * 100 for m in train_history["val_map"]], 'x--', color='#8c564b', linewidth=2, markersize=5, label='mAP x 100')
    axes[1].set_title('Chỉ Số Đánh Giá Tra Cứu (Validation Metrics)', fontsize=14, fontweight='bold', pad=12)
    axes[1].set_xlabel('Epoch', fontsize=12, labelpad=8)
    axes[1].set_ylabel('Điểm số (%)', fontsize=12, labelpad=8)
    axes[1].legend(fontsize=11, loc='center right')
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].set_xlim(0, 60)

    plt.tight_layout()
    save_fig_all(fig, 'training_metrics_curves.png')
    plt.close(fig)

# ==========================================
# 2. BIỂU ĐỒ 2: SO SÁNH VALIDATION VS TEST SETS
# ==========================================
def plot_val_vs_test_comparison():
    fig, ax = plt.subplots(figsize=(12, 6.5))

    categories = ['Recall@1', 'Recall@5', 'Recall@10', 'mAP (%)']
    
    # Best Epoch 57 (index 56)
    idx_best = 56
    val_metrics = [
        train_history["val_r1"][idx_best],
        train_history["val_r5"][idx_best],
        train_history["val_r10"][idx_best],
        train_history["val_map"][idx_best] * 100
    ]

    test_all_metrics = [
        test_metrics["test_all"]["Recall@1"],
        test_metrics["test_all"]["Recall@5"],
        test_metrics["test_all"]["Recall@10"],
        test_metrics["test_all"]["mAP"] * 100
    ]

    test_leg_metrics = [
        test_metrics["test_legacy"]["Recall@1"],
        test_metrics["test_legacy"]["Recall@5"],
        test_metrics["test_legacy"]["Recall@10"],
        test_metrics["test_legacy"]["mAP"] * 100
    ]

    x = np.arange(len(categories))
    width = 0.25

    rects1 = ax.bar(x - width, val_metrics, width, label='Validation (Best Epoch 57)', color='#43a047', edgecolor='none')
    rects2 = ax.bar(x, test_all_metrics, width, label='Test (Toàn bộ - 13,914 mẫu)', color='#3282b8', edgecolor='none')
    rects3 = ax.bar(x + width, test_leg_metrics, width, label='Test Legacy (Tập con - 2,971 mẫu)', color='#ff851b', edgecolor='none')

    ax.set_title('So Sánh Chỉ Số Đánh Giá Tra Cứu: Validation vs Test Sets', fontsize=15, fontweight='bold', pad=15)
    ax.set_ylabel('Điểm số (%)', fontsize=13, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11, loc='upper left', frameon=True)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    save_fig_all(fig, 'so_sanh_validation_vs_test.png')
    plt.close(fig)

# ==========================================
# 3. BIỂU ĐỒ 3: KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ (TEST SET)
# ==========================================
def plot_test_set_only():
    fig, ax = plt.subplots(figsize=(11, 6))

    categories = ['Recall@1', 'Recall@5', 'Recall@10', 'mAP (%)']

    test_all_metrics = [
        test_metrics["test_all"]["Recall@1"],
        test_metrics["test_all"]["Recall@5"],
        test_metrics["test_all"]["Recall@10"],
        test_metrics["test_all"]["mAP"] * 100
    ]

    test_leg_metrics = [
        test_metrics["test_legacy"]["Recall@1"],
        test_metrics["test_legacy"]["Recall@5"],
        test_metrics["test_legacy"]["Recall@10"],
        test_metrics["test_legacy"]["mAP"] * 100
    ]

    x = np.arange(len(categories))
    width = 0.32

    rects1 = ax.bar(x - width/2, test_all_metrics, width, label='Test Toàn bộ (13,914 mẫu)', color='#2e86ab', edgecolor='none')
    rects2 = ax.bar(x + width/2, test_leg_metrics, width, label='Test Legacy (2,971 mẫu)', color='#ff851b', edgecolor='none')

    ax.set_title('Kết Quả Đánh Giá Trên Tập Kiểm Thử (Test Set)', fontsize=15, fontweight='bold', pad=15)
    ax.set_ylabel('Điểm số (%)', fontsize=13, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.legend(fontsize=12, loc='upper left', frameon=True)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10.5, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    save_fig_all(fig, 'ket_qua_danh_gia_test_set.png')
    plt.close(fig)

# ==========================================
# 4. BIỂU ĐỒ 4A: HÌNH 4 CẬP NHẬT CỘT MODEL THUẦN (TEST TOÀN BỘ 13,914 MẪU)
# ==========================================
def plot_fig04_updated_model_pure_test_all():
    fig, ax = plt.subplots(figsize=(12, 6))

    labels = [
        'Model thuần\n(Test toàn bộ 13.914)',
        'Config B\n(cfg_v5_08b)',
        'An toàn\n(cfg_v5_01)',
        'Chiến thắng\n(cfg_v5_09)',
        'Oracle\n(Trần lý thuyết)'
    ]

    # Metrics
    # Model thuần: test_all Recall@10 = 0.5138, mAP = 0.2313
    r10 = [0.5138, 0.9404, 0.9536, 0.9669, 0.9934]
    maps = [0.2313, 0.8919, 0.9186, 0.9028, 0.9874]

    # Error bars (lower err, upper err)
    # Config B: [0.9007, 0.9735], [0.8477, 0.9314]
    # An toan: [0.9205, 0.9801], [0.8815, 0.9518]
    # Chien thang: [0.9338, 0.9934], [0.8611, 0.9401]
    r10_err_lower = [0.0, 0.9404 - 0.9007, 0.9536 - 0.9205, 0.9669 - 0.9338, 0.0]
    r10_err_upper = [0.0, 0.9735 - 0.9404, 0.9801 - 0.9536, 0.9934 - 0.9669, 0.0]

    map_err_lower = [0.0, 0.8919 - 0.8477, 0.9186 - 0.8815, 0.9028 - 0.8611, 0.0]
    map_err_upper = [0.0, 0.9314 - 0.8919, 0.9518 - 0.9186, 0.9401 - 0.9028, 0.0]

    x = np.arange(len(labels))
    width = 0.35

    rects1 = ax.bar(x - width/2, r10, width, yerr=[r10_err_lower, r10_err_upper],
                    label='Recall@10 (95% CI)', color='#2563eb', capsize=5, edgecolor='#1e40af', linewidth=0.8)
    rects2 = ax.bar(x + width/2, maps, width, yerr=[map_err_lower, map_err_upper],
                    label='mAP (95% CI)', color='#10b981', capsize=5, edgecolor='#047857', linewidth=0.8)

    ax.set_title('So sánh Text→Ảnh: Model thuần (Test toàn bộ) vs Hệ thống (held-out v2)', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Giá trị chỉ số', fontsize=12, fontweight='bold', labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.15)

    # Threshold lines
    ax.axhline(0.85, color='#dc2626', linestyle='--', linewidth=1.8, label='Ngưỡng Recall@10 = 0.85')
    ax.axhline(0.75, color='#d97706', linestyle='-.', linewidth=1.8, label='Ngưỡng mAP = 0.75')

    def autolabel_float(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    autolabel_float(rects1)
    autolabel_float(rects2)

    ax.legend(fontsize=10.5, loc='lower right', frameon=True)
    plt.tight_layout()
    save_fig_all(fig, 'so_sanh_t2i_model_thuan_test_all.png')
    plt.close(fig)

# ==========================================
# 5. BIỂU ĐỒ 4B: HÌNH 4 ĐẦY ĐỦ CẢ HAI GÓC NHÌN MODEL THUẦN
# ==========================================
def plot_fig04_comprehensive_comparison():
    fig, ax = plt.subplots(figsize=(14, 6.5))

    labels = [
        'Model thuần\n(Test 13.914 mẫu)',
        'Model thuần\n(Gallery 1.290 mẫu)',
        'Config B\n(cfg_v5_08b)',
        'An toàn\n(cfg_v5_01)',
        'Chiến thắng\n(cfg_v5_09)',
        'Oracle\n(Trần lý thuyết)'
    ]

    r10 = [0.5138, 0.7020, 0.9404, 0.9536, 0.9669, 0.9934]
    maps = [0.2313, 0.3386, 0.8919, 0.9186, 0.9028, 0.9874]

    r10_err_lower = [0.0, 0.7020 - 0.6291, 0.9404 - 0.9007, 0.9536 - 0.9205, 0.9669 - 0.9338, 0.0]
    r10_err_upper = [0.0, 0.7748 - 0.7020, 0.9735 - 0.9404, 0.9801 - 0.9536, 0.9934 - 0.9669, 0.0]

    map_err_lower = [0.0, 0.3386 - 0.2944, 0.8919 - 0.8477, 0.9186 - 0.8815, 0.9028 - 0.8611, 0.0]
    map_err_upper = [0.0, 0.3870 - 0.3386, 0.9314 - 0.8919, 0.9518 - 0.9186, 0.9401 - 0.9028, 0.0]

    x = np.arange(len(labels))
    width = 0.35

    rects1 = ax.bar(x - width/2, r10, width, yerr=[r10_err_lower, r10_err_upper],
                    label='Recall@10 (95% CI)', color='#2563eb', capsize=5, edgecolor='#1e40af', linewidth=0.8)
    rects2 = ax.bar(x + width/2, maps, width, yerr=[map_err_lower, map_err_upper],
                    label='mAP (95% CI)', color='#10b981', capsize=5, edgecolor='#047857', linewidth=0.8)

    ax.set_title('So Sánh Toàn Diện: Model Thuần (Các Kích Thước Gallery) vs Hệ Thống Đề Xuất', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Giá trị chỉ số', fontsize=12, fontweight='bold', labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(0, 1.15)

    # Threshold lines
    ax.axhline(0.85, color='#dc2626', linestyle='--', linewidth=1.8, label='Ngưỡng Recall@10 = 0.85')
    ax.axhline(0.75, color='#d97706', linestyle='-.', linewidth=1.8, label='Ngưỡng mAP = 0.75')

    def autolabel_float(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9.2, fontweight='bold')

    autolabel_float(rects1)
    autolabel_float(rects2)

    ax.legend(fontsize=10.5, loc='lower right', frameon=True)
    plt.tight_layout()
    save_fig_all(fig, 'so_sanh_t2i_model_thuan_toan_dien.png')
    plt.close(fig)

if __name__ == '__main__':
    print("Bắt đầu vẽ biểu đồ...")
    plot_training_metrics()
    plot_val_vs_test_comparison()
    plot_test_set_only()
    plot_fig04_updated_model_pure_test_all()
    plot_fig04_comprehensive_comparison()
    print("Hoàn tất tạo tất cả biểu đồ chất lượng cao!")
