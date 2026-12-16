"""Optional smoke test against a running local server."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def test(root, port):
    sample = sorted((root / "val/archery").glob("*.mp4"))[0]
    with sync_playwright() as api:
        browser = api.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True
        )
        page = browser.new_page()
        for width, height in [(1380, 990), (390, 844)]:
            page.set_viewport_size({"width": width, "height": height})
            page.goto(f"http://127.0.0.1:{port}")
            page.locator("#file").set_input_files(str(sample))
            page.locator("#run").click()
            page.locator("#result").wait_for(state="visible")
            page.locator("#track button").first.click()
            assert page.evaluate("document.body.scrollWidth<=innerWidth")
            page.locator("#compare").click()
            page.wait_for_function(
                'document.querySelector("#comparison").textContent.includes("matching decisions")'
            )
            with page.expect_download() as download:
                page.locator("#save").click()
            data = json.loads(download.value.path().read_text())
            assert data["windows"][0]["calls"] in (1, 5)
            assert data["reference"]["windows"][0]["calls"] == 5
            page.locator("#task").select_option("movement")
            assert not page.locator("#result").is_visible()
            print(width, data["windows"][0])
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8121)
    args = parser.parse_args()
    test(args.root, args.port)
