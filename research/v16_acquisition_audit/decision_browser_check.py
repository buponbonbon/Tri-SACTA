"""Exercise the running V16 console in headless Chromium."""

import argparse
import json
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright


CASE = "mhealth-5-0.005-0.010"


def smoke(url, screenshot, expected):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path="/usr/bin/chromium", headless=True,
                                            args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1365, "height": 1040})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.get_by_text("Cần thêm cặp", exact=True).wait_for()

        def choose(case, method, budget=None, state="Cần thêm cặp"):
            page.locator("#scenario").select_option(case)
            page.locator("#strategy").select_option(method)
            if budget is not None:
                page.locator("#budget").fill(str(budget))
            page.locator("#start").click()
            page.get_by_text(state, exact=True).wait_for()
            page.locator("#start").wait_for()

        def finish(label):
            with page.expect_response(lambda r: r.url.endswith("/api/advance")
                                      and r.json()["state"] != "pair") as response:
                page.locator("#run").click()
                page.get_by_text(label, exact=True).wait_for()
            result = response.value.json()
            assert result["verification"]["verified"]
            return result

        choose("demo-retain", "directed", 0, "Hết ngân sách")
        assert page.locator("#pair").is_disabled()
        choose("demo-retain", "directed")
        page.locator("#pair").click()
        page.wait_for_function("document.querySelector('#used').textContent.startsWith('1 /')")
        retained = finish("Giữ lịch cố định")
        choose("exact-switch", "minimax")
        planned = finish("Chuyển sang thích ứng")
        choose(CASE, "witness")
        real = finish("Chuyển sang thích ứng")
        assert (real["used"], real["state"], real["solver"]) == (expected["used"], expected["state"], "fast")
        with page.expect_response(lambda r: r.url.endswith("/api/predict")) as prediction:
            page.locator("#sample-button").click()
        sample = prediction.value.json()
        assert 0 <= sample["prediction"] < 12
        page.locator("#sample-result").wait_for()
        if screenshot:
            page.screenshot(path=str(screenshot))

        timing = page.evaluate("""async ({session, rows}) => {
          const results = [];
          for (let i = 0; i < 30; i++) {
            const start = performance.now();
            const response = await fetch('/api/predict', {
              method: 'POST', headers: {'Content-Type': 'application/json'},
              body: JSON.stringify({session, row: i * Math.floor(rows / 30)})
            });
            const sample = await response.json();
            if (!response.ok) throw Error(sample.error);
            results.push({ms: performance.now() - start, sample});
          }
          return results;
        }""", {"session": real["session"], "rows": real["cohort_rows"]})
        for reading in timing:
            signals = [p["signal"] for p in reading["sample"]["trace"]]
            assert len(signals) <= 2 and len(set(signals)) == len(signals)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        assert not errors, errors
        browser.close()
    milliseconds = sorted(r["ms"] for r in timing)
    return {"verified": True, "mobile_width_px": 390, "retained_demo_pairs": retained["used"],
            "minimax_demo_pairs": planned["used"], "real_case": CASE, "real_case_pairs": real["used"],
            "real_case_state": real["state"], "real_case_solver": real["solver"],
            "requests": len(timing), "http_median_ms": median(milliseconds), "http_p95_ms": milliseconds[28],
            "sensor_reads": [len(x["sample"]["trace"]) for x in timing]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3100")
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    result = smoke(args.url, args.screenshot, json.loads(args.expected.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
