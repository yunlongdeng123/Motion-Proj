"""Check the final diagnosis page and every loaded image in offline Chrome."""

from playwright.sync_api import sync_playwright

from build_diagnosis import REPORT, json, read, sha, write


def main():
    index = REPORT / "index.html"
    evidence = REPORT / "diagnosis_metrics.json"
    evidence_data = read(evidence)
    records = []
    chrome = "C:/Program Files/Google/Chrome/Application/chrome.exe"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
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
            assert len(images) == 6 + 2 * len(evidence_data["attribution"])
            assert images[:6] == [[480, 320]] * 6
            assert all(w and h for w, h in images)
            assert not errors and page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            records.append({"width": width, "decoded_images": images, "page_errors": errors})
            page.close()
        version = browser.version
        browser.close()
    receipt = dict(status="REAL_CHROME_PASSED", chrome_version=version,
                   index_sha256=sha(index), metrics_sha256=sha(evidence), records=records)
    write(REPORT / "diagnosis_browser_validation.json", json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
