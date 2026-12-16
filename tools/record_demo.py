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


# ---------------------------------------------------------------- 程式說明頁（在瀏覽器裡顯示，和介面操作錄在同一支影片）
def _func_lines(path, name, cls=None):
    """回傳函式在原始檔中的 (行號, 程式碼) 串列，略過 docstring。程式碼直接從原始檔讀出，不另外手抄。"""
    import ast
    src = (ROOT / path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    nodes = tree.body
    if cls:
        nodes = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    skip = set()
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant):
        skip = set(range(fn.body[0].lineno, fn.body[0].end_lineno + 1))
    lines = src.splitlines()
    return [(i, lines[i - 1]) for i in range(fn.lineno, fn.end_lineno + 1) if i not in skip]


def _code_html(path, rows, marks, size=17, label=""):
    import html
    out = []
    for no, line in rows:
        hit = any(m in line for m in marks)
        bg = "background:rgba(37,125,224,0.16);" if hit else ""
        out.append(f'<div style="{bg}padding:0 10px;white-space:pre"><span style="color:#8a94a0;display:inline-block;'
                   f'width:44px;text-align:right;margin-right:16px">{no}</span>{html.escape(line)}</div>')
    return (f'<div style="font:{size}px/1.5 Consolas,monospace;color:#1b2530;background:#f4f6f9;border-radius:10px;'
            f'padding:12px 0;overflow:hidden"><div style="font:600 15px \'Microsoft JhengHei\';color:#5c5c5c;'
            f'padding:0 18px 6px"><b style="color:#257de0">{label}</b>{"　" if label else ""}{path}</div>{"".join(out)}</div>')


def _page(title, sub, body):
    return (f'<html><body style="margin:0;font-family:\'Microsoft JhengHei\',sans-serif;background:#fff;color:#191919">'
            f'<div style="padding:34px 56px 0"><div style="font:700 36px \'Microsoft JhengHei\'">{title}</div>'
            f'<div style="font:20px \'Microsoft JhengHei\';color:#5c5c5c;margin:6px 0 22px">{sub}</div>{body}</div></body></html>')


def code_pages():
    import base64
    arch = base64.b64encode((ROOT / "docs" / "diagrams" / "architecture.png").read_bytes()).decode()
    mods = [("src/conveyor/", "讀取 Tablesort 原始幀（去馬賽克、白平衡）；自動產生標準答案"),
            ("src/detect/", "偵測器：自訓 YOLO11s、OWLv2 開放詞彙（文字提示＋分數校正）"),
            ("src/tracker/", "依官方 ByteTrack 改寫，三項改良都是可切換的設定"),
            ("src/app/pipeline.py", "每一幀：偵測 → 追蹤 → 越線計數＋可信度 → 接觸／卡料警示"),
            ("src/app/app.py", "Gradio 網頁介面（監控、原版 vs 改良版、實驗結果）"),
            ("src/experiments/", "壓力測試：抽幀、遮擋帶、偵測擾動；TrackEval 評估")]
    rows = "".join(f'<div style="margin-bottom:16px"><div style="font:600 19px Consolas,monospace;color:#257de0">{a}</div>'
                   f'<div style="font:18px \'Microsoft JhengHei\';color:#333;margin-top:3px">{b}</div></div>' for a, b in mods)
    p1 = _page("程式說明：系統架構與模組", "原始錄影 → 偵測 → 追蹤 → 計數與警示 → 網頁介面",
               f'<div style="display:flex;gap:40px;align-items:flex-start">'
               f'<img src="data:image/png;base64,{arch}" style="width:860px;border-radius:8px">'
               f'<div style="flex:1;padding-top:8px">{rows}</div></div>')
    bt = "src/tracker/byte_tracker.py"
    belt = _code_html(bt, _func_lines(bt, "_observe_belt", "BYTETracker"),
                      ["self._disp_hist.append", "best = score.argmax()", "self._belt_v = d[near]"], size=17)
    p2 = _page("改良一：輸送帶速度先驗", "前後幀所有框兩兩相減，累積最近 30 組相鄰幀一起投票，取票數最多的位移",
               f'<div style="width:1180px">{belt}</div>')
    cd = _code_html(bt, _func_lines(bt, "center_distance"), ["return d / (gate"], size=16, label="改良二：中心距離成本")
    snap = _code_html(bt, _func_lines(bt, "_snap_shape", "STrack"), ["self.mean[2], self.mean[3] = a, h"], size=16,
                      label="改良三：形狀採用偵測值")
    act = _code_html(bt, _func_lines(bt, "activate", "STrack")[:6], ["self.mean[4:6] = init_vel"], size=16,
                     label="新軌跡以輸送帶速度起始")
    shape = base64.b64encode((ROOT / "figures" / "fig6_shape_demo.png").read_bytes()).decode()
    snap += f'<img src="data:image/png;base64,{shape}" style="width:100%;margin-top:16px;border-radius:8px">'
    p3 = _page("改良二、三：中心距離配對、形狀採用偵測值", "新軌跡也用輸送帶速度起始，第二幀就配得上",
               f'<div style="display:flex;gap:28px"><div style="flex:1">{cd}<div style="height:18px"></div>{act}</div>'
               f'<div style="flex:1">{snap}</div></div>')
    return [p1, p2, p3]


def record(raw_dir):
    clock = Clock()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        ctx = b.new_context(viewport=VIEW, record_video_dir=str(raw_dir), record_video_size=VIEW)
        page = ctx.new_page()
        pages = code_pages()
        clock.t0 = time.time()
        # 0. 程式說明
        page.set_content(pages[0])
        cap(page, "程式說明：以 ByteTrack 為基礎，針對高速輸送帶改良的產線監控系統", 5)
        cap(page, "藍色為本專題新增：輸送帶速度先驗、中心距離配對、形狀修正、計數可信度", 5)
        page.set_content(pages[1])
        cap(page, "原版的新軌跡速度是 0、框又不重疊，第二幀就配不上；先從框的位移投票估出輸送帶速度", 6)
        cap(page, "真實位移每幀都出現、票數累積；配錯的位移每次不同、票數分散", 4)
        page.set_content(pages[2])
        cap(page, "高速時改比中心距離；形狀直接用偵測框，只濾波位置（圓柱旋轉時框才不會太寬）", 7)

        # 1. 圓柱，自訓 YOLO，改良版
        page.goto(URL)
        page.wait_for_selector("text=開始監控")
        page.get_by_label("範例錄影").first.click()
        page.wait_for_timeout(600)
        page.get_by_role("option", name="cylinders_06").click()
        cap(page, "功能操作：選擇圓柱錄影（Zenodo 真實分選機，192.9 fps）；自訓 YOLO11s＋改良版追蹤", 4)
        page.get_by_role("button", name="開始監控").click()
        cap(page, "偵測 → 追蹤 → 計數（運算中，影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('h3')].some(h => h.innerText.includes('計數'))")
        cap(page, "綠框＝已計數、藍框＝追蹤中；每個工件都有穩定的 ID")
        play_videos(page, 7)
        smooth_scroll(page, 700, 1500)
        cap(page, "計數事件附可信度（確定／待確認＋原因）；異常警示：工件接觸、滯留卡料", 5)
        smooth_scroll(page, 0, 1000)

        # 1b. 開放詞彙（延續期中 Owl_Sam）：OWLv2、文字提示、每 4 幀偵測一次
        page.get_by_label("OWLv2 開放詞彙（文字提示，零樣本）").check()
        page.wait_for_timeout(600)
        page.get_by_role("textbox", name="文字提示", exact=False).fill(
            "a green cylinder|a small green plastic cylinder, a peppercorn|a small round seed")
        cap(page, "延續期中：改用 OWLv2，只輸入文字提示（兩個類別），不需標註、不需訓練", 4)
        set_slider(page, "輸送帶速度倍率", 4)
        set_slider(page, "最多處理幀數", 200)
        cap(page, "OWLv2 比較慢，每 4 幀才偵測一次，中間交給改良版追蹤", 3)
        page.get_by_role("button", name="開始監控").click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('li')].some(l => l.innerText.includes('各類別'))")
        smooth_scroll(page, 0, 600)
        cap(page, "框上標出類別；類別由整條軌跡投票決定，不會逐幀跳動")
        play_videos(page, 5)
        smooth_scroll(page, 450, 1200)
        cap(page, "各類別數量：綠色圓柱與胡椒粒分開統計", 3)
        smooth_scroll(page, 0, 600)

        # 2. 原版 vs 改良版
        page.get_by_role("tab", name="原版 vs 改良版").click()
        page.wait_for_timeout(600)
        cap(page, "同一段胡椒粒錄影：原版 ByteTrack vs 改良版", 2)
        page.get_by_role("button", name="比較").click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('strong')].filter(s => s.innerText.includes('ByteTrack') || s.innerText.includes('改良版')).length >= 2")
        cap(page, "左：原版沒有任何軌跡被確認，計數為 0；右：改良版每顆都被追蹤並計數")
        play_videos(page, 7)

        # 3. 實驗結果
        page.get_by_role("tab", name="實驗結果").click()
        page.wait_for_timeout(1200)
        cap(page, "實驗結果：抽幀模擬 1～8 倍速，原版在任何速度都幾乎數不到；改良版 6 倍速內誤差 ≤ 1.2%", 5)
        smooth_scroll(page, 1300, 1500)
        cap(page, "OWLv2 零樣本＋改良版追蹤：每 2～6 幀偵測一次時計數誤差 ≤ 3.3%", 4)
        smooth_scroll(page, 1950, 1500)
        cap(page, "題目指定比較：只用高信心框 vs 完整 ByteTrack（MOT17 與輸送帶）", 4)
        cap(page, "")
        page.wait_for_timeout(600)
        video = page.video.path()
        ctx.close()
        b.close()
    return Path(video), clock.fast


def postprocess(raw, fast, out, speedup=8.0, max_wait=5.0):
    """把等待片段至少加速 speedup 倍、且每段壓到 max_wait 秒以內，其餘原速，輸出 H.264 mp4。"""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    segs, t = [], 0.0
    for a, b in fast:
        if a > t:
            segs.append((t, a, 1.0))
        segs.append((a, b, max(speedup, (b - a) / max_wait)))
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
