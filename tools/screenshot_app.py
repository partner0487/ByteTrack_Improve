"""自動操作 Gradio 介面並截圖（報告「功能截圖」用）。先啟動 python -m src.app.app。

用法：python tools/screenshot_app.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "ui"
URL = "http://127.0.0.1:7860/"


def seek(page, t):
    """影片跳到第 t 秒並暫停（預設停在第 1 幀，還沒開始計數）。"""
    page.evaluate("""t => Promise.all([...document.querySelectorAll('video')].filter(v => v.src).map(v =>
        new Promise(res => { v.pause(); v.addEventListener('seeked', res, {once: true});
                             v.currentTime = Math.min(t, (v.duration || t) - 0.1); })))""", t)
    page.wait_for_timeout(800)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        page = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        page.goto(URL)
        page.wait_for_selector("text=開始監控")

        # 1. 產線監控：預設（自訓 YOLO、改良版、原速、400 幀）
        page.get_by_role("button", name="開始監控").click()
        page.wait_for_selector("text=計數事件", timeout=10000)
        page.wait_for_function("() => [...document.querySelectorAll('h3')].some(h => h.innerText.includes('計數'))",
                               timeout=600000)
        page.wait_for_timeout(3000)
        seek(page, 12.0)
        page.screenshot(path=str(OUT / "ui_monitor.png"), full_page=True)

        # 2. 原版 vs 改良版
        page.get_by_role("tab", name="原版 vs 改良版").click()
        page.get_by_role("button", name="比較").click()
        page.wait_for_function("() => [...document.querySelectorAll('strong')].filter(s => s.innerText.includes('ByteTrack') || s.innerText.includes('改良版')).length >= 2",
                               timeout=900000)
        page.wait_for_timeout(3000)
        seek(page, 5.0)
        page.screenshot(path=str(OUT / "ui_compare.png"), full_page=True)

        # 3. 實驗結果、系統說明
        page.get_by_role("tab", name="實驗結果").click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "ui_results.png"), full_page=True)
        page.get_by_role("tab", name="系統說明").click()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "ui_about.png"), full_page=True)
        b.close()
    print("saved", OUT)


if __name__ == "__main__":
    main()
