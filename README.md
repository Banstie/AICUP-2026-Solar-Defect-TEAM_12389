# AI CUP 2026 太陽能板瑕疵檢測與根因分析 — 官方審查繳交包（TEAM_12389）

本資料夾為完全獨立、可跨平台重現之最終系統繳交包，完整包含**模型權重、訓練集表格特徵、參數設定、推論／訓練原始碼、官方格式驗證工具，以及 Google Colab 與本機 Windows AMD RX 9070 XT（ROCm）雙執行環境腳本**。

- **隊伍編號**：`TEAM_12389`（代表帳號：`bunny90111`）
- **公榜成績（Public）**：`0.8719047`（Rank `99 / 368`）
- **私榜成績（Private）**：`0.8426413`（Rank `64 / 368`，前 `17.4%`；Baseline `0.6523`）

---

## 一、快速下載模型權重與 2×2 合成訓練資料（GitHub Releases `v1.0.0`）

因 5 個 PyTorch 模型權重單檔超過 GitHub 100 MB 限制（約 106 MB／檔），本隊已將完整權重（`weights.zip`，11 個檔案共 `786 MB`）與自製 2×2 密集合成資料（`synthetic_data_2x2.zip`，900 個檔案共 `152 MB`）託管於本儲存庫的 **GitHub Releases `v1.0.0`**：

```bash
git clone https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389.git
cd AICUP-2026-Solar-Defect-TEAM_12389

# 一鍵下載並還原 weights/ 與 synthetic_data_2x2/（僅執行推論可加 --weights-only）
python download_assets.py
```

亦可直接前往 [Releases v1.0.0](https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389/releases/tag/v1.0.0) 手動下載 `weights.zip` 與 `synthetic_data_2x2.zip` 並解壓至儲存庫根目錄（確認解出 `weights/*.pt`、`weights/*.pkl` 與 `synthetic_data_2x2/images/train_2x2/`）。

> **個資與隱私說明**：正式報告書 PDF（內含隊員電話、Email 與代表簽名）已依競賽規則直接上傳至 AI CUP 報告檢核系統並寄送副本至大會指定信箱，公開 GitHub 儲存庫未收錄 `report/` 目錄以保護隊員個資。

---

## 二、資料夾結構說明

```
AICUP-2026-Solar-Defect-TEAM_12389/
├── README.md                           # 本說明文件（Colab + 本機 RX 9070 XT 操作步驟）
├── download_assets.py                  # 一鍵自 GitHub Releases v1.0.0 下載權重與合成資料
├── requirements_colab.txt              # Google Colab (Linux CUDA) 套件需求
├── requirements_local_9070xt.txt       # 本機 Windows + AMD RX 9070 XT (ROCm 7.2.1) 套件版本
├── run_colab.ipynb                     # Google Colab 一鍵執行 Notebook
├── run_local_9070xt.ps1                # 本機 Windows AMD RX 9070 XT 一鍵推論與驗證腳本
├── infer.py                            # 端到端推論入口（原始 Test 影像 -> submission.json）
├── train.py                            # 模組化訓練入口（支援各階段重現訓練）
├── configs/
│   ├── best_cfg_f1_v2.json             # 融合權重與門檻設定
│   ├── cv_folds.json                   # 4-Fold 群組防洩漏切分表
│   ├── reason_clusters.json            # 根因文字代表句設定
│   ├── p15_raptor_split.json           # InfraredSolarModules 預訓練切分清單
│   ├── inv_ironbow_32.npy              # 偽彩反查溫度 LUT
│   └── test_images.csv                 # 官方測試影像清單（1,392 張）
├── weights/                            # 由 Release v1.0.0 weights.zip 還原（11 檔）
│   ├── eo_yolo11s_1024_f1.pt           # Stage-1 EO YOLO11s-seg
│   ├── ir_yolo11s_960_f1_v2.pt         # Stage-1 IR 基底 YOLO11s-seg
│   ├── ir_yolo11m_p36v2_fp32polish_f1.pt # Stage-1 IR Clean-3ch FP32-Polish YOLO11m-seg
│   ├── stage2_eo_f1.pt                 # Stage-2 EO 4ch ConvNeXt-Tiny
│   ├── stage2_ir_f1_v2.pt              # Stage-2 IR 4ch ConvNeXt-Tiny (v2)
│   ├── stage2_ir_f1_v4.pt              # Stage-2 IR 4ch ConvNeXt-Tiny (v4 一致性精調)
│   ├── ir_morph_v1_fold1.pt            # DualViewMorphNet V1 (6ch + physical size)
│   ├── ir_morph_v3_raptor_fold1.pt     # DualViewMorphNet V3 (Raptor-12 預訓練微調)
│   ├── gt_module_features.pkl          # Training-only 模組特徵表
│   ├── gt_ir_inv_features.pkl          # Training-only IR 網域不變特徵表
│   └── p1_micro_train_feats_seed20261127.pkl # Training-only 微型面板特徵表
├── synthetic_data_2x2/                 # 由 Release v1.0.0 synthetic_data_2x2.zip 還原（450 張 PNG + 450 TXT）
├── src/                                # 跨平台核心前處理、模型推論與後處理模組
├── author_kit/                         # 官方提交檢查工具（make_submission.py, test_images.csv）
├── report_figures/                     # 報告用架構圖與 Fold-1 驗證案例圖（fig1–fig8）
└── verified_submission/                # 已上傳之最終基準 JSON 與實測重現驗證報告
```

---

## 三、執行方式 1：Google Colab（Linux + NVIDIA GPU，主辦單位審查環境）

1. 於 Google Colab 執行 `!git clone https://github.com/Banstie/AICUP-2026-Solar-Defect-TEAM_12389.git` 並執行 `python download_assets.py`（或將完整資料夾連同官方 `9_30_test_set` 上傳至 Google Drive）。
2. 以 Google Colab 開啟 [`run_colab.ipynb`](run_colab.ipynb)，於「執行階段 → 變更執行階段類型」選擇 **GPU（T4 / L4 / A100）**。
3. 依序執行 Notebook 儲存格（或於 Colab 終端機執行）：

```bash
pip install -q -r requirements_colab.txt

python infer.py \
  --full \
  --backend cuda \
  --data-dir /content/drive/MyDrive/9_30_test_set \
  --out submission_colab_repro.json \
  --compare-against verified_submission/sub_1204_S3_polish1536_safe1to1_pruneTail85_EOpure_c09.json \
  --report-out verified_submission/repro_colab_report.json

python author_kit/make_submission.py --check submission_colab_repro.json --test-images configs/test_images.csv
```

> **說明**：`--backend cuda` 會啟用標準 cuDNN 加速，並可直接接受指向 `9_30_test_set` 或包含 `test/` 之 `data/` 目錄的 `--data-dir`。

---

## 四、執行方式 2：本機 Windows + AMD Radeon RX 9070 XT（ROCm）

本機開發與驗證環境為 **Windows 11 + Python 3.12.10 + PyTorch 2.9.1+rocm7.2.1（AMD Radeon RX 9070 XT）**。

### 為什麼地端 RX 9070 XT 需要專用設定？
1. 在 Windows ROCm RDNA4 環境下，部分 MIOpen convolution 與 PyTorch boolean indexing 核心在混合精度或預設 `cudnn.enabled=True` 下可能發生不穩定或形狀錯位；
2. `src/device_utils.py` 於 `--backend rocm`（或自動偵測到 `torch.version.hip`）時，會自動設定 `torch.backends.cudnn.enabled = False`（使用原生 HIP kernel）、`cv2.setNumThreads(2)` 與 `torch.set_num_threads(4)`，並在 YOLO segmentation 訓練時自動啟用 `v8SegmentationLoss` CPU 同步修補與 `amp=False`（FP32 Polish）。

### 一鍵執行端到端重現與驗證
於專案根目錄或 `03_官方審查繳交包/` 內以 PowerShell 執行：

```powershell
powershell -ExecutionPolicy Bypass -File "03_官方審查繳交包\run_local_9070xt.ps1"
```

或手動指定參數（例如快速 10 張冒煙測試）：

```powershell
..\.venv\Scripts\python.exe infer.py --smoke-n 10 --backend rocm --data-dir ..\data --out verified_submission\smoke.json
```

---

## 五、訓練流程重現（`train.py`）

所有訓練僅讀取標註訓練集（`train/`）與選用外部資料集（`external_data/InfraredSolarModules`），並嚴格依照 `configs/cv_folds.json` 進行 4-Fold 群組防洩漏切分。

```bash
# 先檢查路徑與環境（不覆寫權重）
python train.py --dry-run --data-dir ../data

# 依序執行完整資料準備與各階段訓練（Colab 請用 --backend cuda；本機 RX 9070 XT 請用 --backend rocm）
python train.py --stage prep        --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage yolo_eo     --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage yolo_ir     --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage yolo_polish --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage stage2      --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage morph_v1    --backend auto --data-dir ../data --out-dir repro_train_outputs
python train.py --stage raptor      --backend auto --data-dir ../data --external-data-dir ../external_data --out-dir repro_train_outputs
python train.py --stage tabular     --backend auto --data-dir ../data --out-dir repro_train_outputs
# 或一次依序執行全部階段（含 prep -> tabular），並自動匯出至 repro_train_outputs/exported_weights：
# python train.py --stage all --backend auto --data-dir ../data --external-data-dir ../external_data --out-dir repro_train_outputs
# 使用重訓後產出之權重執行端到端推論：
# python infer.py --full --backend auto --data-dir ../data --weights-dir repro_train_outputs/exported_weights --out submission_retrained.json
```

### 地端 RX 9070 XT 實測重現驗證紀錄
- 執行 `powershell -ExecutionPolicy Bypass -File "03_官方審查繳交包\run_local_9070xt.ps1"` 已實測通過（詳細報告見 [`verified_submission/repro_verification_report.json`](verified_submission/repro_verification_report.json)）：
  - **總耗時**：`1606.36` 秒（`696 EO + 696 IR = 1,392` 張原始影像端到端重算）
  - **推論峰值 GPU 記憶體**：於 `AMD Radeon RX 9070 XT（ROCm）` 冒煙實測（`--smoke-n 10 --backend rocm`，各階段模型依序載入並釋放）量測為 **`2,170.3 MB`（`Allocated`） / `2,934.0 MB`（`Reserved`）**
  - **Google Colab Pro（Tesla T4, CUDA 13.0）實機驗證**：實測安裝 `requirements_colab.txt` 並執行 `--smoke-n 10 --backend cuda`（`10 EO + 10 IR = 20` 張）耗時 `130.79` 秒（峰值 VRAM `9,385.6 MB Allocated / 9,434.0 MB Reserved`），與官方最後提交檔比對 `20/20` 張物件數完全一致（`solar_panel 693/693`、`hotspot 11/11` 於 `IoU@0.95` 100% 吻合）
  - **官方格式檢查**：`author_kit/make_submission.py --check` 回傳碼 `0`（`6.51 MB`、`64,375` 個物件：`solar_panel 63,024`、`hotspot 1,297`、`crack 54`）
  - **100% Bit-for-Bit 重現**：重現輸出 `repro_local_9070xt.json` 與官方最後提交檔之 SHA-256 **完全一致**（`4e725ef927e4ea10998bb47d0862d508b12c09985d4d30dd5e01b5e61333ddab`），`IoU@0.95` 吻合率 `100%`。
