# ============================================================
# FER-2013 Full Pipeline Runner
# Chains: CNN (already running) -> MobileNetV2 -> VGG -> Eval
# ============================================================

$PYTHON = ".\venv310\Scripts\python"
$CHECKPOINTS = ".\checkpoints"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  FER-2013 Full Training Pipeline" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# --- Step 1: EfficientNetV2 (Hero Model) ---
Write-Host "`n[1/4] Training EfficientNetV2 (50 epochs, batch=64)..." -ForegroundColor Yellow
& $PYTHON src/train.py --model efficientnet --epochs 50 --batch_size 64
if ($LASTEXITCODE -ne 0) {
    Write-Host "EfficientNet training failed. Aborting." -ForegroundColor Red
    exit 1
}
Write-Host "EfficientNet training complete!" -ForegroundColor Green

# --- Step 2: MobileNetV2 ---
Write-Host "`n[2/4] Training MobileNetV2 (30 epochs, batch=32)..." -ForegroundColor Yellow
& $PYTHON src/train.py --model mobilenet --epochs 30 --batch_size 32
if ($LASTEXITCODE -ne 0) {
    Write-Host "MobileNetV2 training failed. Aborting." -ForegroundColor Red
    exit 1
}
Write-Host "MobileNetV2 training complete!" -ForegroundColor Green

# --- Step 3: VGG Variant ---
Write-Host "`n[3/4] Training VGG Variant (50 epochs, batch=64)..." -ForegroundColor Yellow
& $PYTHON src/train.py --model vgg_variant --epochs 50 --batch_size 64
if ($LASTEXITCODE -ne 0) {
    Write-Host "VGG training failed. Aborting." -ForegroundColor Red
    exit 1
}
Write-Host "VGG training complete!" -ForegroundColor Green

# --- Step 4: Evaluate best model ---
Write-Host "`n[4/4] Evaluating the most recently trained best model..." -ForegroundColor Yellow

$best = Get-ChildItem "$CHECKPOINTS\*.h5" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "  Using: $($best.FullName)" -ForegroundColor Cyan
& $PYTHON src/evaluate.py --model_path $best.FullName

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "  All done! Check confusion_matrix.png" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
