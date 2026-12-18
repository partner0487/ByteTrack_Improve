# 產線多物件追蹤監控系統（ByteTrack 輸送帶改良）

智慧加工系統期末專題｜主題七：多物件追蹤之智慧產線視覺監控系統

原版 ByteTrack 在真實高速輸送帶（光學分選機錄影，192.9 fps）上，相鄰兩幀的框幾乎不重疊（IoU≈0.03），172 顆胡椒粒只數到 1 顆。本專題加入**輸送帶速度先驗**與**中心距離匹配**，原速～6 倍速的計數誤差降到 ≤ 1.2%，並整合計數可信度標記、異常警示與 Gradio 介面。

延續期中專題（文字提示的開放詞彙偵測），偵測器也可以換成 **OWLv2**：只輸入文字提示、不需標註與訓練，搭配改良版追蹤每 k 幀偵測一次，k = 2～6 時計數誤差胡椒粒 ≤ 3.3%、圓柱 ≤ 1.4%。

## 介面

Demo 影片（90 秒，含程式說明與操作；比較時會暫停放大說明）：[figures/demo.mp4](figures/demo.mp4)

選一個範例場景就能開始，偵測器與計數方式由場景決定：Tablesort 輸送帶用自訓 YOLO11s 越線計數，網路上的行李箱、雞蛋輸送帶影片與期中專題的螺絲影片用 OWLv2 文字提示，行人用 COCO YOLO11s。

**監控（輸送帶）**：追蹤影片、計數、待確認標記、輸送帶速度與異常警示（接觸／滯留）。

![監控（輸送帶）](figures/ui/readme_monitor.png)

**比較：原版 vs 改良版**：同一段錄影、同一個偵測器，只換追蹤器。2 倍速時原版 ByteTrack 一顆都數不到，改良版數到 138 顆。

![原版 vs 改良版](figures/ui/readme_compare.png)

**監控（網路輸送帶影片＋OWLv2）**：Mixkit 的行李箱與雞蛋輸送帶影片，只給文字提示（`suitcase`、`egg`），沒有訓練、沒有標註，越線計數與人工核對一致（行李箱 2 個、雞蛋 2 顆）。OWLv2 只認類別不管位置，會框到輸送帶外的袋子、失焦的羽毛，所以每段影片設定輸送帶範圍（ROI，畫面上的白線），範圍外的偵測框不進追蹤器。這兩段物件比自己的大小移動得慢，速度倍率到 8 倍原版 ByteTrack 也數對；原版要到每幀移動接近物件大小才會失效（胡椒粒）。

![監控（行李箱，OWLv2 零樣本）](figures/ui/readme_belt.png)

**比較：期中 vs 期末**：期中專題的螺絲影片、同一個 OWLv2 偵測器。左邊是期中做法（每幀各自偵測、計數），落定後每幀數量的相鄰差約 1 個；右邊加上改良版追蹤，每個物件有固定 ID，相鄰差 0.06 個。影片沒有標註，只比較穩定度。

![期中 vs 期末](figures/ui/readme_midterm.png)

**監控（行人）**：MOT17 三段固定鏡頭影片，越過中線計一次，遮擋後接回的軌跡標成待確認。行人場景的比較頁是題目指定的「只用高信心框 vs 完整 ByteTrack」。

![監控（行人）](figures/ui/readme_people.png)

## 安裝
```bash
git clone --recursive https://github.com/partner0487/ByteTrack_Improve.git
cd ByteTrack_Improve
conda create -n bytetrack python=3.10 -y
conda activate bytetrack
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
第三方程式碼以 git submodule 放在 `third_party/`：ByteTrack 官方（MIT）、TrackEval（MIT）。如果 clone 時沒加 `--recursive`，請執行 `git submodule update --init`。

## 執行介面
```bash
conda activate bytetrack
python -m src.app.app        # 開 http://127.0.0.1:7860
```
範例場景只列出已經準備好的資料：Tablesort 輸送帶需要 `weights/conveyor_yolo11s.pt` 與 `data/zenodo_tablesort/<錄影>/`，行李箱、雞蛋、螺絲與行人影片用 `python tools/make_samples.py` 產生（見下方資料）。
OWLv2 場景第一次執行會自動下載 OWLv2（google/owlv2-base-patch16-ensemble，約 600 MB）；文字提示沿用期中格式：逗號分隔類別、`|` 分隔同義描述，只支援英文。

## 資料
| 資料 | 取得方式 | 放置位置 |
|---|---|---|
| Zenodo Tablesort 胡椒粒第 3 段 | https://doi.org/10.5281/zenodo.5138524（CC BY 4.0，2.4 GB，zip 為 Deflate64，請用 7-Zip 解） | `data/zenodo_tablesort/peppercorns_03/*.png` |
| Zenodo Tablesort 圓柱第 6 段 | https://doi.org/10.5281/zenodo.5142705（10.9 GB） | `data/zenodo_tablesort/cylinders_06/*.png` |
| 作者軌跡 CSV | https://doi.org/10.5281/zenodo.5506551 | `data/zenodo_tablesort/` |
| MOT17 | https://motchallenge.net/data/MOT17/ | `data/MOT17/MOT17/train/` |
| ByteTrack 消融權重 | ByteTrack README「ByteTrack_ablation」 | `weights/bytetrack_ablation.pth.tar` |
| 介面範例影片 | `python tools/make_samples.py`：MOT17-02／04／09 轉成 mp4；下載 Mixkit #32822（期中的螺絲影片）、#46499（行李箱輸送帶）、#46052（雞蛋輸送帶）（Mixkit 授權不允許轉散布原檔） | `data/samples/` |

Zenodo 單線下載很慢，可用 `bash tools/pdownload.sh <網址> <輸出檔> 16` 分段下載（下載後請比對頁面上的 MD5）。

## 重現實驗
兩段錄影（`peppercorns_03`、`cylinders_06`）流程相同，以下以 `<seq>` 表示。
```bash
conda activate bytetrack
# 1. 輸送帶自動標準答案（偵測框＋追蹤 ID），並和作者的軌跡比較
python -m src.conveyor.build_gt --frames data/zenodo_tablesort/<seq> --out data/conveyor/<seq>
python tools/gt_validation.py
# 2. 壓力測試（抽幀 × 遮擋 × 偵測擾動 × 追蹤器設定，門檻切割偵測）
python -m src.experiments.conveyor_bench --seq data/conveyor/peppercorns_03 --out results/peppercorns_03
python -m src.experiments.conveyor_bench --seq data/conveyor/cylinders_06 --out results/cylinders_06 --bands 0,80 --drops 0,0.1,0.2
# 3. 偵測器：兩段錄影前半部訓練，後半部只用來評估
python -m src.detect.make_yolo_dataset --seqs peppercorns_03 cylinders_06 --out data/yolo_conveyor_mix
yolo train model=yolo11s.pt data=data/yolo_conveyor_mix/data.yaml imgsz=1152 epochs=40 batch=8
python tools/eval_yolo.py --weights weights/conveyor_yolo11s.pt
python -m src.detect.yolo_conveyor --weights weights/conveyor_yolo11s.pt --seq <seq>
python -m src.experiments.conveyor_bench --seq data/conveyor/peppercorns_03 --out results/peppercorns_03_yolo --dets dets_yolo.txt --start 380 --bands 0,80,160 --drops 0
python -m src.experiments.conveyor_bench --seq data/conveyor/cylinders_06 --out results/cylinders_06_yolo --dets dets_yolo.txt --start 1751 --bands 0,80,160 --drops 0
# 4. 開放詞彙（OWLv2 零樣本）：可行性、偵測快取與分數校正、追蹤、計數拆解
python tools/owl_zeroshot_eval.py
python -m src.detect.owl_conveyor --seq peppercorns_03 --start 380
python -m src.detect.owl_conveyor --seq cylinders_06 --start 1751
python -m src.experiments.conveyor_bench --seq data/conveyor/peppercorns_03 --out results/owl/peppercorns_03 --dets dets_owlv2.txt --start 380 --bands 0,80 --drops 0
python -m src.experiments.conveyor_bench --seq data/conveyor/cylinders_06 --out results/owl/cylinders_06 --dets dets_owlv2.txt --start 1751 --bands 0,80 --drops 0
python tools/diagnose_overcount.py --seq peppercorns_03 --dets dets_owlv2.txt --start 380 --skips 1,2,4,6,8
python tools/diagnose_overcount.py --seq peppercorns_03 --dets dets_yolo.txt --start 380 --skips 1,2,4,6,8
# 5. MOT17：只用高信心框 vs 完整 ByteTrack
python -m src.detect.yolox_mot17
python -m src.experiments.mot17_eval
# 6. 期中 vs 期末（螺絲影片，逐幀計數 vs 追蹤的數量穩定度）
python tools/make_samples.py
python tools/midterm_compare.py
# 7. 圖表、並排影片、介面截圖、Demo 影片
python -m src.viz.make_figures
python tools/make_compare_video.py --speed 2 --start 380 --max_frames 190 --out figures/compare_2x.mp4
python tools/screenshot_app.py          # 需先啟動介面
python tools/record_demo.py             # 需先啟動介面
```

## 程式結構
```
src/tracker/byte_tracker.py   ByteTrack（可切換：只用高信心框、輸送帶速度先驗、中心距離匹配、形狀採用偵測值）
src/conveyor/                 Tablesort 讀取（Bayer→BGR）、自動標準答案
src/detect/                   YOLO 資料集、輸送帶偵測快取、OWLv2 開放詞彙偵測與分數校正、MOT17 YOLOX 偵測快取
src/eval/metrics.py           HOTA／MOTA／IDF1（TrackEval）
src/experiments/              輸送帶壓力測試、MOT17 評估
src/app/                      監控流程（計數、待確認、警示；期中的逐幀計數）與 Gradio 介面
src/viz/                      圖表
docs/                         開發紀錄、架構圖（docs/diagrams/architecture.dot）
tools/                        下載、驗證、評估、影片、截圖
```
