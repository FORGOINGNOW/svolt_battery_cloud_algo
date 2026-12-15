"""Local browser smoke test. Creates two normal backtest record, never submits reviews."""

from pathlib import Path
from playwright.sync_api import sync_playwright

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1020})
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "response",
            lambda res: errors.append(res.url) if res.status >= 400 else None,
        )
        page.goto("http://127.0.0.1:8310/")
        page.locator("tbody tr").first.wait_for()
        page.wait_for_timeout(300)
        page.screenshot(path=root / "reports/phm/dashboard.png")
        page.get_by_label("搜索车辆").fill("041")
        page.get_by_text("诊断 →").first.click()
        page.get_by_label("工况").select_option(index=2)
        page.locator(".matrix").wait_for()
        assert page.locator(".matrix div").count() == 24
        assert page.locator("canvas").count() == 3
        page.locator("nav button").nth(2).click()
        page.locator("textarea").wait_for()
        page.get_by_label("案例搜索").fill("漏检")
        assert page.locator(".case").count() >= 1
        page.locator("nav button").nth(3).click()
        page.get_by_text("运行回测", exact=True).click()
        page.locator(".kpis strong").first.get_by_text("100.0%", exact=True).wait_for()
        page.get_by_label("版本").select_option("1.3.1")
        page.get_by_text("运行回测", exact=True).click()
        page.get_by_text("70.0%", exact=True).wait_for()
        page.locator("nav button").nth(4).click()
        page.get_by_label("NASA 电芯").select_option("B0018")
        page.get_by_text("末次容量", exact=False).wait_for()
        page.wait_for_timeout(350)
        assert page.locator("canvas").count() == 4
        page.screenshot(path=root / "reports/phm/lifecycle.png")
        page.locator("nav button").nth(5).click()
        page.get_by_text("PatchTST", exact=True).wait_for()
        assert page.locator("tbody tr").count() == 4
        page.set_viewport_size({"width": 390, "height": 844})
        for k in range(6):
            page.locator("nav button").nth(k).click()
            page.wait_for_timeout(400)
            assert page.evaluate("document.body.scrollWidth") == 390
        page.goto("http://127.0.0.1:8310/challenge")
        assert page.locator("#cases tr").count() == 10
        assert page.evaluate("document.body.scrollWidth") == 390
        page.goto("http://127.0.0.1:8310/docs")
        page.locator(".opblock").first.wait_for()
        print("Swagger operations", page.locator(".opblock").count())
        assert not errors, errors
        browser.close()
        print("PASS desktop, mobile, controls, charts and Swagger")
