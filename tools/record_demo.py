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
            ("src/app/pipeline.py", "Monitor 逐幀：偵測 → 追蹤 → 計數＋可信度 → 警示；PerFrameCounter：期中的逐幀計數"),
            ("src/app/app.py", "Gradio 網頁介面（監控、比較、實驗結果）"),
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


# ---------------------------------------------------------------- 比較時暫停、放大、箭頭說明
ANNOT_JS = """({items, scale, focus}) => {
  const app = document.querySelector('gradio-app') || document.body;
  const vids = [...document.querySelectorAll('video')].filter(v => v.src && v.offsetParent);
  const cr = app.getBoundingClientRect();
  app.style.position = 'relative';
  let lay = document.getElementById('demo-annot');
  if (lay) lay.remove();
  lay = document.createElement('div'); lay.id = 'demo-annot';
  Object.assign(lay.style, {position: 'absolute', left: 0, top: 0, width: cr.width + 'px', height: cr.height + 'px',
                            pointerEvents: 'none', zIndex: 9999});
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('width', cr.width); svg.setAttribute('height', cr.height);
  svg.innerHTML = '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">' +
                  '<path d="M0,0 L10,5 L0,10 z" fill="#f2a600"/></marker></defs>';
  lay.appendChild(svg);
  const pts = [];
  for (const it of items) {
    const v = vids[it.video]; const r = v.getBoundingClientRect();
    const s = Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
    const ox = r.left + (r.width - v.videoWidth * s) / 2 - cr.left, oy = r.top + (r.height - v.videoHeight * s) / 2 - cr.top;
    const [x1, y1, x2, y2] = it.box.map((q, i) => i % 2 ? oy + q * s : ox + q * s);
    const pad = 6;
    const rc = document.createElementNS(ns, 'rect');
    Object.entries({x: x1 - pad, y: y1 - pad, width: x2 - x1 + 2 * pad, height: y2 - y1 + 2 * pad, rx: 6,
                    fill: 'none', stroke: '#f2a600', 'stroke-width': 4}).forEach(([k, q]) => rc.setAttribute(k, q));
    svg.appendChild(rc);
    const lx = (x1 + x2) / 2 + it.dx, ly = y1 - pad + it.dy;
    const ln = document.createElementNS(ns, 'line');
    Object.entries({x1: lx, y1: ly, x2: (x1 + x2) / 2, y2: y1 - pad - 4, stroke: '#f2a600', 'stroke-width': 4,
                    'marker-end': 'url(#ah)'}).forEach(([k, q]) => ln.setAttribute(k, q));
    svg.appendChild(ln);
    const lb = document.createElement('div');
    lb.innerHTML = it.text;
    Object.assign(lb.style, {position: 'absolute', left: lx + 'px', top: ly + 'px', transform: 'translate(-50%, -100%)',
      background: 'rgba(27,37,48,0.94)', color: '#fff', padding: '6px 12px', borderRadius: '7px', whiteSpace: 'nowrap', textAlign: 'center', lineHeight: '1.45',
      font: '600 15px "Microsoft JhengHei", sans-serif', border: '2px solid #f2a600'});
    lay.appendChild(lb);
    pts.push([(x1 + x2) / 2, (y1 + y2) / 2 + focus]);
  }
  app.appendChild(lay);
  // 放大：讓所有標註點的中心移到畫面中央
  const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  const tx = innerWidth / 2 - cr.left - scale * cx, ty = innerHeight / 2 - cr.top - scale * cy;
  app.style.transformOrigin = '0 0'; app.style.transition = 'transform 0.9s ease';
  app.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
}"""

UNZOOM_JS = """() => { const app = document.querySelector('gradio-app') || document.body;
  app.style.transform = ''; const l = document.getElementById('demo-annot'); if (l) l.remove(); }"""


def pause_at(page, t):
    """可見的影片都跳到第 t 秒並暫停（左右同一幀）。"""
    page.evaluate("""t => Promise.all([...document.querySelectorAll('video')].filter(v => v.src && v.offsetParent).map(v =>
        new Promise(res => { v.pause(); v.addEventListener('seeked', res, {once: true}); v.currentTime = t; })))""", t)
    page.wait_for_timeout(500)


def resume(page):
    page.evaluate(UNZOOM_JS)
    page.wait_for_timeout(900)
    page.evaluate("() => document.querySelectorAll('video').forEach(v => { if (v.src && v.offsetParent) v.play(); })")


def annotate(page, items, scale=1.6, focus=0):
    page.evaluate(ANNOT_JS, {"items": items, "scale": scale, "focus": focus})
    page.wait_for_timeout(1000)


def plan_targets():
    """離線跑一次和介面相同的流程（同樣的偵測與追蹤，結果相同），找出暫停時要指的物件。"""
    import sys
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import src.app.app as A
    from src.app.pipeline import PerFrameCounter, Monitor

    def iou(a, b):
        iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih + 1e-9)

    out = {}
    # 輸送帶：2 倍速、300 幀；原版沒有軌跡，改良版挑一顆在畫面中段、還沒越線的
    _, (orig, imp), _ = A.run_sides(DEMO_BELT, [{}, A.IMPROVED], 2, 300)
    from src.conveyor.frames import list_frames, load_frame
    H, W = load_frame(list_frames(A.SCENES[DEMO_BELT]["src"])[0]).shape[:2]
    f = 150
    trs = [t for t in imp.per_frame[f - 1]["tracks"] if 0.3 * H < (t[2] + t[4]) / 2 < 0.65 * H]
    t = min(trs, key=lambda t: abs((t[1] + t[3]) / 2 - W / 2))
    out["belt"] = dict(frame=f, box=list(t[1:]), tid=int(t[0]), orig_tracks=len(orig.per_frame[f - 1]["tracks"]),
                       n_orig=len(orig.events), n_imp=len(imp.events))
    # 期中影片：右邊追蹤中、左邊這一幀沒偵測到（前一幀或後一幀有）的螺絲，挑畫面前景（下半部）
    _, (pf, mon), _ = A.run_sides(DEMO_SCREW, ["perframe", A.IMPROVED], 1, 300, A.SCREW_PROMPT)
    best = None
    for f in range(120, len(pf.per_frame) - 1):
        left = pf.per_frame[f - 1]["boxes"]
        near = pf.per_frame[f - 2]["boxes"] + pf.per_frame[f]["boxes"]
        for t in mon.per_frame[f - 1]["tracks"]:
            b = t[1:]
            cx, cy, area = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * (b[3] - b[1])
            # 整顆在畫面內、前景（清楚）、靠近中間，標籤和放大後才看得清楚
            if not (350 < cy < 600 and b[3] < 660 and 250 < cx < 1030 and 2500 < area < 15000):
                continue
            if max([iou(b, l) for l in left] or [0]) < 0.2 and max([iou(b, l) for l in near] or [0]) >= 0.5:
                score = cy - abs(cx - 640) * 0.3
                if best is None or score > best[0]:
                    best = (score, f, b, int(t[0]), pf.per_frame[f - 1]["n"], mon.per_frame[f - 1]["n_tracks"])
    _, f, b, tid, nl, nr = best
    out["screw"] = dict(frame=f, box=list(b), tid=tid, n_left=nl, n_right=nr,
                        jit_left=A._jitter([r["n"] for r in pf.per_frame])[1],
                        jit_right=A._jitter([r["n_tracks"] for r in mon.per_frame])[1])
    print("targets", out)
    return out


DEMO_BELT = "輸送帶・胡椒粒"
DEMO_SCREW = "螺絲掉落（期中專題影片）"
DEMO_PEOPLE = "行人・商店門口（MOT17-09）"


def frame_time(f):
    return (f - 1) / 30 + 0.012      # 標註影片以 30 fps 輸出


def record(raw_dir):
    targets = plan_targets()
    clock = Clock()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        ctx = b.new_context(viewport=VIEW, record_video_dir=str(raw_dir), record_video_size=VIEW)
        page = ctx.new_page()
        pages = code_pages()
        clock.t0 = time.time()
        # 0. 程式說明
        page.set_content(pages[0])
        cap(page, "程式說明：影格 → 偵測 → 追蹤 → 計數與警示 → 網頁介面；藍色為本專題新增", 5)
        page.set_content(pages[1])
        cap(page, "改良一：前後幀框的位移投票，估出輸送帶速度，新軌跡用它起始", 5)
        page.set_content(pages[2])
        cap(page, "改良二、三：高速時改比中心距離；框的形狀直接用偵測值", 5)

        # 1. 監控：胡椒粒
        page.goto(URL)
        page.get_by_role("button", name="開始", exact=True).wait_for()
        cap(page, "功能操作：選範例場景就能開始，偵測器與計數方式由場景決定", 3)
        page.get_by_role("button", name="開始", exact=True).click()
        cap(page, "偵測 → 追蹤 → 計數（運算中，影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('h3')].some(h => h.offsetParent && h.innerText.includes('計數'))")
        cap(page, "綠框＝已計數、藍框＝追蹤中；下方另有計數可信度與異常警示")
        play_videos(page, 5)

        # 2. 比較：原版 vs 改良版（輸送帶）
        page.get_by_role("tab", name="比較").click()
        page.wait_for_timeout(600)
        cap(page, "比較：同一段胡椒粒錄影、同一個偵測器，只換追蹤器（2 倍速）", 2)
        page.get_by_role("button", name="比較", exact=True).click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, """() => [...document.querySelectorAll('h3')].filter(h => h.offsetParent && h.innerText.includes('計數')).length >= 2""")
        cap(page, "")
        play_videos(page, 3)
        tb = targets["belt"]
        pause_at(page, frame_time(tb["frame"]))
        cap(page, "暫停放大：同一幀、同一顆胡椒粒")
        annotate(page, [dict(video=0, box=tb["box"], text="原版：沒有框<br>軌跡建立不起來 → 不會計數", dx=0, dy=-60),
                        dict(video=1, box=tb["box"], text=f"改良版：ID {tb['tid']} 持續追蹤<br>越過計數線就計數", dx=0, dy=-60)],
                 scale=1.45, focus=-50)
        page.wait_for_timeout(4500)
        cap(page, "相鄰兩幀的框幾乎不重疊：原版靠重疊配對而失敗，改良版靠輸送帶速度預測位置", 4)
        resume(page)
        cap(page, f"結果：原版計數 {tb['n_orig']} 顆，改良版計數 {tb['n_imp']} 顆", 3)

        # 3. 比較：期中 vs 期末（期中影片）
        pick_scene(page, DEMO_SCREW, nth=1)
        cap(page, "期中 vs 期末：期中專題的螺絲影片，同一個 OWLv2 文字提示偵測器", 3)
        page.get_by_role("button", name="比較", exact=True).click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, """() => [...document.querySelectorAll('h3')].some(h => h.offsetParent && h.innerText.includes('最後一幀追蹤中'))""")
        cap(page, "左：期中做法，每一幀各自偵測、各自計數；右：期末加上改良版追蹤")
        play_videos(page, 4)
        ts = targets["screw"]
        pause_at(page, frame_time(ts["frame"]))
        cap(page, "暫停放大：同一幀、同一顆螺絲")
        annotate(page, [dict(video=0, box=ts["box"], text="期中：這一幀沒偵測到<br>數量少 1（下一幀又出現）", dx=0, dy=-70),
                        dict(video=1, box=ts["box"], text=f"期末：追蹤器記得它（ID {ts['tid']}）<br>數量不會跳", dx=0, dy=-70)],
                 scale=1.35, focus=-70)
        page.wait_for_timeout(4500)
        resume(page)
        smooth_scroll(page, 420, 1000)
        cap(page, f"後半段每幀數量：期中相鄰兩幀平均差 {ts['jit_left']:.2f} 個（數字一直跳），期末 {ts['jit_right']:.2f} 個", 4)
        smooth_scroll(page, 0, 800)

        # 4. 監控：行人（MOT17）
        page.get_by_role("tab", name="監控").click()
        page.wait_for_timeout(500)
        pick_scene(page, DEMO_PEOPLE)
        cap(page, "同一套追蹤也能用在行人：MOT17 商店門口，越線人次", 2)
        page.get_by_role("button", name="開始", exact=True).click()
        cap(page, "運算中（影片快轉）")
        wait_fast(page, clock, "() => [...document.querySelectorAll('h3')].some(h => h.offsetParent && h.innerText.includes('越線人次'))")
        cap(page, "越過中間的線就計一次；被遮擋後接回的軌跡標成「待確認」")
        play_videos(page, 5)

        # 5. 實驗結果
        page.get_by_role("tab", name="實驗結果").click()
        page.wait_for_timeout(1000)
        cap(page, "實驗結果：原版在任何速度都幾乎數不到；改良版 6 倍速內計數誤差 ≤ 1.2%", 5)
        cap(page, "")
        page.wait_for_timeout(500)
        video = page.video.path()
        ctx.close()
        b.close()
    return Path(video), clock.fast


def pick_scene(page, name, nth=0):
    page.get_by_label("範例場景").nth(nth).click()
    page.get_by_role("option", name=name).click()
    page.wait_for_timeout(700)


def postprocess(raw, fast, out, speedup=8.0, max_wait=3.0):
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
