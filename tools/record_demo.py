"""自動操作 Gradio 介面並錄成 Demo 影片（畫面上附中文字幕；等待運算的片段後製時快轉）。

先啟動介面：python -m src.app.app
用法：python tools/record_demo.py [--out figures/demo.mp4]
"""
import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:7860/"
VIEW = {"width": 1600, "height": 900}

CAPTION_JS = """t => {
  let d = document.getElementById('demo-cap');
  if (!d) {
    d = document.createElement('div'); d.id = 'demo-cap';
    Object.assign(d.style, {position: 'fixed', left: '50%', bottom: '28px', transform: 'translateX(-50%)',
      background: 'rgba(27,37,48,0.92)', color: '#fff', padding: '12px 26px', borderRadius: '10px',
      font: '600 24px "Microsoft JhengHei", sans-serif', zIndex: 99999, maxWidth: '88%', textAlign: 'center',
      boxShadow: '0 4px 18px rgba(0,0,0,0.25)'});
    document.body.appendChild(d);
  }
  d.style.display = t ? 'block' : 'none'; d.textContent = t;
}"""


class Clock:
    """記錄每段「等待運算」的起訖時間，後製時快轉。"""

    def __init__(self):
        self.t0 = time.time()
        self.fast = []

    def now(self):
        return time.time() - self.t0


def cap(page, text, hold=0):
    page.evaluate(CAPTION_JS, text)
    if hold:
        page.wait_for_timeout(int(hold * 1000))


def play_videos(page, seconds):
    page.evaluate("() => document.querySelectorAll('video').forEach(v => { if (v.src) { v.currentTime = 0; v.muted = true; v.play(); } })")
    page.wait_for_timeout(int(seconds * 1000))


def wait_fast(page, clock, fn, timeout=900000):
    a = clock.now()
    page.wait_for_function(fn, timeout=timeout)
    clock.fast.append((a, clock.now()))


def smooth_scroll(page, y, ms=1200):
    page.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y)
    page.wait_for_timeout(ms)


def set_slider(page, label, value):
    inp = page.get_by_label(label, exact=False).locator("xpath=ancestor::div[contains(@class,'block')][1]//input[@type='number']").first
    inp.fill(str(value))
    inp.press("Enter")
    page.wait_for_timeout(400)


def record(raw_dir):
    clock = Clock()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        ctx = b.new_context(viewport=VIEW, record_video_dir=str(raw_dir), record_video_size=VIEW)
        page = ctx.new_page()
        clock.t0 = time.time()
        page.goto(URL)
        page.wait_for_selector("text=開始監控")
        cap(page, "產線多物件追蹤監控系統：以 ByteTrack 為基礎，針對高速輸送帶改良", 4)
        cap(page, "範例：Zenodo Tablesort 光學分選機的真實錄影（192.9 fps）", 3)

        # 1. 圓柱，自訓 YOLO，改良版
        page.get_by_label("範例錄影").first.click()
        page.wait_for_timeout(600)
        page.get_by_role("option", name="cylinders_06").click()
        cap(page, "選擇圓柱錄影；偵測器用自訓 YOLO11s，追蹤器用改良版", 3)
        page.get_by_role("button", name="開始監控").click()
        cap(page, "偵測 → 追蹤 → 計數（運算中，影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('h3')].some(h => h.innerText.includes('計數'))")
        cap(page, "綠框＝已計數、藍框＝追蹤中；每個工件都有穩定的 ID")
        play_videos(page, 9)
        cap(page, "下方：產量、估計輸送帶速度、累計數量曲線", 0)
        smooth_scroll(page, 700, 1500)
        page.wait_for_timeout(3000)
        cap(page, "計數事件表：每次計數附可信度（確定／待確認＋原因）；異常警示：工件接觸、滯留卡料", 5)
        smooth_scroll(page, 0, 1200)

        # 1b. 開放詞彙（延續期中 Owl_Sam）：OWLv2、文字提示、每 4 幀偵測一次
        page.get_by_label("OWLv2 開放詞彙（文字提示，零樣本）").check()
        page.wait_for_timeout(800)
        cap(page, "延續期中專題：改用 OWLv2 開放詞彙偵測 —— 只輸入文字提示，不需標註、不需訓練", 4)
        page.get_by_role("textbox", name="文字提示", exact=False).fill(
            "a green cylinder|a small green plastic cylinder, a peppercorn|a small round seed")
        cap(page, "提示兩個類別：綠色圓柱、胡椒粒（期中的提示格式：逗號分類別，| 分同義描述）", 4)
        set_slider(page, "輸送帶速度倍率", 4)
        set_slider(page, "最多處理幀數", 200)
        cap(page, "OWLv2 比 YOLO 慢 7～8 倍，所以每 4 幀才偵測一次，中間交給改良版追蹤", 4)
        page.get_by_role("button", name="開始監控").click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('li')].some(l => l.innerText.includes('各類別'))")
        cap(page, "框上標出類別；類別由整條軌跡投票決定，不會逐幀跳動")
        play_videos(page, 6)
        smooth_scroll(page, 450, 1200)
        cap(page, "各類別數量：綠色圓柱與胡椒粒分開統計", 4)
        smooth_scroll(page, 0, 1000)

        # 2. 原版 vs 改良版
        page.get_by_role("tab", name="原版 vs 改良版").click()
        page.wait_for_timeout(800)
        cap(page, "同一段胡椒粒錄影，比較原版 ByteTrack 與改良版", 3)
        page.get_by_role("button", name="比較").click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('strong')].filter(s => s.innerText.includes('ByteTrack') || s.innerText.includes('改良版')).length >= 2")
        cap(page, "左：原版 —— 相鄰兩幀的框幾乎不重疊，沒有任何軌跡被確認，計數為 0")
        play_videos(page, 6)
        cap(page, "右：改良版 —— 輸送帶速度先驗＋中心距離配對，每顆都被追蹤並計數", 6)

        # 3. 實驗結果
        page.get_by_role("tab", name="實驗結果").click()
        page.wait_for_timeout(1500)
        cap(page, "實驗結果：用抽幀模擬 1～8 倍速，原版在任何速度都幾乎數不到", 5)
        smooth_scroll(page, 650, 1500)
        cap(page, "換成圓柱驗證時，發現並修正「框的形狀落後」的問題，結論相同", 5)
        smooth_scroll(page, 1300, 1500)
        cap(page, "開放詞彙 OWLv2（零樣本）＋改良版追蹤：抽幀 2～6 倍時計數誤差 ≤ 3.3%", 5)
        cap(page, "每幀都偵測反而多數：同一顆被追成兩條軌跡；間隔拉大後減少", 5)
        smooth_scroll(page, 1950, 1500)
        cap(page, "老師指定比較：只用高信心框 vs 完整 ByteTrack（輸送帶與 MOT17）", 5)
        smooth_scroll(page, 0, 800)

        # 4. 系統說明
        page.get_by_role("tab", name="系統說明").click()
        page.wait_for_timeout(1200)
        cap(page, "系統架構：偵測（自訓 YOLO／開放詞彙 OWLv2）→ 追蹤（三項產線改良）→ 計數與可信度 → 異常警示", 5)
        cap(page, "")
        page.wait_for_timeout(800)
        video = page.video.path()
        ctx.close()
        b.close()
    return Path(video), clock.fast


def postprocess(raw, fast, out, speedup=8.0):
    """把等待片段加速 speedup 倍，其餘原速，輸出 H.264 mp4。"""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    segs, t = [], 0.0
    for a, b in fast:
        if a > t:
            segs.append((t, a, 1.0))
        segs.append((a, b, speedup))
        t = b
    segs.append((t, None, 1.0))
    parts = []
    for i, (a, b, k) in enumerate(segs):
        end = f":end={b:.3f}" if b is not None else ""
        parts.append(f"[0:v]trim=start={a:.3f}{end},setpts=(PTS-STARTPTS)/{k}[v{i}]")
    filt = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0,fps=30[out]"
    tmp = Path(tempfile.mkdtemp()) / "demo.mp4"
    subprocess.run([ff, "-loglevel", "error", "-y", "-i", str(raw), "-filter_complex", filt, "-map", "[out]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", str(tmp)], check=True)
    shutil.move(str(tmp), str(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures" / "demo.mp4"))
    a = ap.parse_args()
    raw_dir = Path(tempfile.mkdtemp())
    raw, fast = record(raw_dir)
    print("raw", raw, "fast segments", json.dumps([(round(x, 1), round(y, 1)) for x, y in fast]))
    postprocess(raw, fast, Path(a.out))
    print("saved", a.out)


if __name__ == "__main__":
    main()
