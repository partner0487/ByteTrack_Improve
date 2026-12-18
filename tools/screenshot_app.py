"""自動操作 Gradio 介面並截圖（報告、README 的「功能截圖」用）。先啟動 python -m src.app.app。

用法：python tools/screenshot_app.py [--only belt]
輸出 figures/ui/：ui_monitor（輸送帶監控）、ui_compare（原版 vs 改良版）、ui_midterm（期中 vs 期末）、
ui_people（行人）、ui_belt（網路輸送帶影片＋OWLv2）、ui_results（實驗結果）
"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "ui"
URL = os.environ.get("APP_URL", "http://127.0.0.1:7860/")


def seek(page, t):
    """所有影片跳到第 t 秒並暫停。"""
    page.evaluate("""t => Promise.all([...document.querySelectorAll('video')].filter(v => v.src && v.offsetParent).map(v =>
        new Promise(res => { v.pause(); v.addEventListener('seeked', res, {once: true});
                             v.currentTime = Math.min(t, (v.duration || t) - 0.1); })))""", t)
    page.wait_for_timeout(800)


def pick_scene(page, name, nth=0):
    page.get_by_label("範例場景").nth(nth).click()
    page.get_by_role("option", name=name).click()
    page.wait_for_timeout(600)


def wait_h3(page, text, n=1, timeout=900000):
    """等到畫面上（可見的）標題含 text 的有 n 個。"""
    page.wait_for_function("""([t, n]) => [...document.querySelectorAll('h3')]
        .filter(h => h.offsetParent && h.innerText.includes(t)).length >= n""", arg=[text, n], timeout=timeout)
    page.wait_for_timeout(3000)


def clear_h3(page):
    """把舊結果標題清掉，避免等待條件被上一輪的結果滿足。"""
    page.evaluate("() => document.querySelectorAll('h3').forEach(h => h.innerText = '')")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        page = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        page.goto(URL)
        page.get_by_role("button", name="開始", exact=True).wait_for()

        # 網路輸送帶影片（行李箱，OWLv2 零樣本）：第 444 幀（輸出 30 fps → 14.8 秒）第二個行李箱越線
        pick_scene(page, "輸送帶・行李箱（OWLv2 零樣本）")
        clear_h3(page)
        page.get_by_role("button", name="開始", exact=True).click()
        wait_h3(page, "計數")
        seek(page, 15.4)
        page.screenshot(path=str(OUT / "ui_belt.png"), full_page=True)
        if "--only" in sys.argv:
            b.close()
            return
        pick_scene(page, "輸送帶・胡椒粒")

        # 1. 監控：輸送帶・胡椒粒（自訓 YOLO11s、改良版、原速）
        page.get_by_role("button", name="開始", exact=True).click()
        wait_h3(page, "計數")
        seek(page, 12.0)
        page.screenshot(path=str(OUT / "ui_monitor.png"), full_page=True)

        # 2. 監控：行人（商店門口）
        pick_scene(page, "行人・商店門口（MOT17-09）")
        clear_h3(page)
        page.get_by_role("button", name="開始", exact=True).click()
        wait_h3(page, "越線人次")
        seek(page, 6.0)
        page.screenshot(path=str(OUT / "ui_people.png"), full_page=True)

        # 3. 比較：輸送帶・胡椒粒，2 倍速
        page.get_by_role("tab", name="比較").click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="比較", exact=True).click()
        wait_h3(page, "計數", 2)
        seek(page, 5.0)
        page.screenshot(path=str(OUT / "ui_compare.png"), full_page=True)

        # 4. 比較：期中影片（期中逐幀計數 vs 期末追蹤）
        pick_scene(page, "螺絲掉落（期中專題影片）", nth=1)
        clear_h3(page)
        page.get_by_role("button", name="比較", exact=True).click()
        wait_h3(page, "最後一幀追蹤中")
        seek(page, 6.0)
        page.screenshot(path=str(OUT / "ui_midterm.png"), full_page=True)

        # 5. 實驗結果
        page.get_by_role("tab", name="實驗結果").click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "ui_results.png"), full_page=True)
        b.close()
    print("saved", OUT)


if __name__ == "__main__":
    main()
