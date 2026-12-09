"""Verify both milestone pages and every referenced complete RGB in Chrome."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from build_capture_screen import REPORT, read, sha, prior


def decode(image, path):
    image.evaluate("(img) => img.decode()")
    assert image.get_attribute("src") == path
    assert image.evaluate("(img) => img.naturalWidth===480&&img.naturalHeight===320")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=(5000, 10000), required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--chrome", default="C:/Program Files/Google/Chrome/Application/chrome.exe")
    args = parser.parse_args()
    report = (args.report or REPORT / f"step_{args.step:06d}").resolve()
    summary = report / "metrics.json"
    evidence = read(summary)
    assert evidence["step"] == args.step and len(evidence["capture_focus"]) == 2
    index = report / "index.html"
    main_page = report / "main_views.html"
    target = next(row for row in evidence["rows"] if (row["raw"], row["camera"]) == prior.TARGET)
    expected = [p for row in [target, *evidence["capture_focus"]] for p in row["images"].values()]
    records = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True)
        for width in (1440, 780, 375):
            page = browser.new_page(viewport=dict(width=width, height=950))
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(index.as_uri())
            assert page.locator("img").count() == len(expected)
            for i, path in enumerate(expected):
                decode(page.locator("img").nth(i), path)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
            page.goto(main_page.as_uri())
            assert page.locator("#raw").input_value() == "39"
            assert page.locator("#camera").input_value() == "CAM_FRONT_LEFT"
            page.locator("#mark").check()
            assert page.locator("#panel-screened .roi").is_visible()
            count = 0
            for row in evidence["rows"]:
                page.select_option("#raw", str(row["raw"]))
                page.select_option("#camera", row["camera"])
                for name, path in row["images"].items():
                    decode(page.locator(f"#image-{name}"), path)
                    count += 1
            assert not errors and page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
            records.append(dict(width=width, artifact_images=len(expected), main_view_images=count, errors=errors))
            page.close()
        version = browser.version
        browser.close()
    output = dict(status="REAL_CHROME_PASSED", step=args.step, browser_version=version,
                  index_sha256=sha(index), main_views_sha256=sha(main_page), metrics_sha256=sha(summary), records=records)
    prior.write(report / "browser_validation.json", json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
