# Cài môi trường và kiểm tra trước khi chạy app — một lệnh (chạy tại thư mục gốc repo):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1            # cài/kiểm tra
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Run       # cài/kiểm tra rồi mở app
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -CheckOnly # chỉ kiểm tra, không cài gì
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Lan       # kiểm tra rồi mở app cho máy khác
#                                                                              # cùng mạng (điện thoại) qua trình duyệt
#
# Việc làm: (1) tạo .venv_siglip2 bằng Python 3.12 nếu chưa có; (2) cài torch CUDA 12.4 + requirements_siglip2.txt;
# (3) kiểm tra checkpoint (SHA-256 khớp config.yaml), gallery mặc định có manifest.json khớp hash (Hash Guard),
#     base model đã có trong cache HuggingFace; (4) -Run: mở app (Chay_ung_dung.bat).
# Không tải checkpoint hay dữ liệu (checkpoint do người dùng train trên Colab và chép vào data/checkpoints_siglip2/).
param([switch]$Run, [switch]$CheckOnly, [switch]$Lan)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$venvPy = ".venv_siglip2\Scripts\python.exe"
$ok = $true
function Say($msg, $color = "Gray") { Write-Host $msg -ForegroundColor $color }

# 1. Môi trường
if (-not (Test-Path $venvPy)) {
    if ($CheckOnly) { Say "[THIẾU] .venv_siglip2 chưa có" Red; exit 1 }
    $py = $null
    try { $py = (& py -3.12 -c "import sys;print(sys.executable)") } catch {}
    if (-not $py) { Say "[LỖI] Không tìm thấy Python 3.12 (lệnh 'py -3.12'). Cài Python 3.12 rồi chạy lại." Red; exit 1 }
    Say "Tạo .venv_siglip2 bằng $py ..."
    & $py -m venv .venv_siglip2
}
if (-not $CheckOnly) {
    Say "Cài torch 2.6.0 + CUDA 12.4 (bỏ qua nếu đã có) ..."
    & $venvPy -m pip install --disable-pip-version-check -q "torch==2.6.0" "torchvision==0.21.0" --index-url https://download.pytorch.org/whl/cu124
    Say "Cài requirements_siglip2.txt ..."
    & $venvPy -m pip install --disable-pip-version-check -q -r requirements_siglip2.txt
}

# 2-3. Kiểm tra checkpoint, Hash Guard của gallery mặc định, cache base model
$check = @'
import json, pathlib, sys, yaml, hashlib
root = pathlib.Path(".")
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
ok = True
def say(tag, msg):
    print(f"[{tag}] {msg}")
import torch, transformers
print(f"[OK] torch {torch.__version__}, CUDA {'có: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG (chạy CPU, chậm)'}; transformers {transformers.__version__}")
ck = root / cfg["paths"]["checkpoint_file"]
if not ck.is_file():
    say("THIẾU", f"checkpoint {ck}"); ok = False
else:
    h = hashlib.sha256()
    with open(ck, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    if h.hexdigest() == cfg["checkpoint"]["checkpoint_hash"].lower():
        say("OK", f"checkpoint {ck} khớp SHA-256 {h.hexdigest()[:12]}…")
    else:
        say("LỖI", f"checkpoint SHA-256 {h.hexdigest()[:12]}… khác config.yaml"); ok = False
src = open("app/main.py", encoding="utf-8").read()
gal = src.split('DEFAULT_GALLERY = "')[1].split('"')[0]
man = root / "index" / gal / "manifest.json"
if not man.is_file():
    say("THIẾU", f"index/{gal}/manifest.json"); ok = False
elif json.load(open(man, encoding="utf-8")).get("checkpoint_hash", "").lower() != cfg["checkpoint"]["checkpoint_hash"].lower():
    say("LỖI", f"index/{gal} dựng bằng checkpoint khác (Hash Guard sẽ từ chối) — chạy scripts/rebuild_indexes_for_checkpoint.py"); ok = False
else:
    say("OK", f"gallery mặc định index/{gal}: Hash Guard khớp")
try:
    from huggingface_hub import snapshot_download
    snapshot_download(cfg["checkpoint"]["model_name"], local_files_only=True, allow_patterns=["*.json"])
    say("OK", f"base model {cfg['checkpoint']['model_name']} có trong cache HuggingFace")
except Exception:
    say("CHÚ Ý", f"chưa có {cfg['checkpoint']['model_name']} trong cache HF — lần chạy đầu cần mạng để tải (~4,5 GB)")
sys.exit(0 if ok else 1)
'@
$tmp = Join-Path $env:TEMP "fashionsearch_setup_check.py"
Set-Content -Path $tmp -Value $check -Encoding utf8
$env:PYTHONIOENCODING = "utf-8"
& $venvPy $tmp
if ($LASTEXITCODE -ne 0) { $ok = $false }
Remove-Item $tmp -ErrorAction SilentlyContinue

if (-not $ok) { Say "Chưa sẵn sàng: sửa các mục [THIẾU]/[LỖI] ở trên." Red; exit 1 }
Say "Sẵn sàng. Mở app: Chay_ung_dung.bat (hoặc chạy lại với -Run)." Green
if ($Lan) {
    # Mặc định Streamlit/desktop chỉ nghe 127.0.0.1. -Lan nghe 0.0.0.0 để điện thoại cùng Wi-Fi mở được.
    $ip = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
        Sort-Object InterfaceMetric | Select-Object -First 1 -ExpandProperty IPAddress
    Say "CẢNH BÁO: mọi máy trong cùng mạng đều mở được ứng dụng này (không có đăng nhập). Chỉ dùng ở mạng tin cậy." Yellow
    Say "Tường lửa Windows có thể hỏi quyền lần đầu: chọn cho phép mạng riêng (Private)." Yellow
    if ($ip) { Say "Mở trên điện thoại: http://${ip}:8501" Green } else { Say "Không tìm thấy địa chỉ IPv4 mạng LAN." Red }
    & $venvPy -m streamlit run app\main.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
}
elseif ($Run) { & cmd /c Chay_ung_dung.bat }
