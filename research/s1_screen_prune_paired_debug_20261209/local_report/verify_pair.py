"""Verify all comparison and optional diagnosis images in offline Chrome."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

from build_pair import REPORT, json, read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=REPORT, type=Path)
    parser.add_argument("--chrome", default="C:/Program Files/Google/Chrome/Application/chrome.exe")
    args = parser.parse_args()
    report = args.report.resolve()
    index = report / "index.html"
    evidence = report / "pair_metrics.json"
    document = read(evidence)
    count = 3 * len(document["views"])
    diagnostic_media = sum(1 for case in document["attribution"].values() for arm in case.values()
                           for name in arm["media"] if name.endswith(".png"))
    records = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True)
        for width in (1440, 780, 375):
            page = browser.new_page(viewport={"width": width, "height": 950})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(index.as_uri())
            page.locator("details").evaluate_all("(items) => items.forEach(item => item.open = true)")
            images = page.locator("img").evaluate_all("""async images => {
                await Promise.all(images.map(image => image.decode()));
                return images.map(image => [image.naturalWidth, image.naturalHeight]);
            }""")
            assert len(images) == count + diagnostic_media
            assert images[:count] == [[480, 320]] * count and all(w and h for w, h in images)
            assert not errors and page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            records.append(dict(width=width, decoded_images=images, page_errors=errors))
            page.close()
        version = browser.version
        browser.close()
    receipt = dict(status="REAL_CHROME_PASSED", step=document["step"], chrome_version=version,
                   index_sha256=sha(index), metrics_sha256=sha(evidence), records=records)
    write(report / "browser_validation.json", json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
