"""Exercise the local-file viewer and one held-out PNG transfer before the new renders arrive."""
from hashlib import sha256
import json
import sys
from tempfile import TemporaryDirectory
from fetch_paired import MEDIA, REPORT, ROOT, STAGE, VIEWS, emit, get_pictures, local_html_check, read_remote
from pathlib import Path
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(STAGE / "review"))
from paired_report import build


def main():
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="C:/Program Files/Google/Chrome/Application/chrome.exe")
        page = browser.new_page()
        page.on("pageerror", lambda ex: errors.append(str(ex)))
        for width in (1440, 780, 375):
            page.set_viewport_size({"width": width, "height": 820})
            page.goto((REPORT / "index.html").as_uri())
            assert page.locator(".node").count() == 4 and page.locator("#phase").inner_text() != "GPU 队列已启动"
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            links = page.locator("a").evaluate_all("(es)=>es.map(e=>e.getAttribute('href'))")
            assert all((REPORT / item).is_file() for item in links)
        browser.close()
    assert not errors, errors
    with TemporaryDirectory(dir=MEDIA) as temp:
        root = Path(temp)
        sample = "trial/039_CAM_FRONT_LEFT.png"
        digest = "a68d77219f463a71dfd1d1d2a43f419f05c2a291a3e7045e8c266a7b6f2f6831"
        assert get_pictures(ROOT / "tmp/review_transfer_check", root, {sample: digest}) == 1
        for arm in ("control", "trial"):
            folder = root / arm
            folder.mkdir(exist_ok=True)
            for fn in ("render.png", "actual.png"):
                (folder / fn).hardlink_to(root / sample)
            rows = []
            for raw, cam in sorted(VIEWS):
                row = dict(raw=raw, camera=cam, valid_pixels=1, valid_psnr_db=25.,
                           image="render.png", actual="actual.png", actual_sha256=digest)
                if (raw, cam) in ((44, "CAM_FRONT"), (49, "CAM_FRONT")):
                    row["artifact_region"] = dict(strong_magenta_pixels=1, region_mae_gray=1.)
                if (raw, cam) in ((39, "CAM_FRONT_LEFT"), (119, "CAM_FRONT_LEFT")):
                    row["background_region"] = dict(mae=1., measured_mae=2.)
                rows.append(row)
            emit(folder / "manifest.json", {"rows": rows, "binding": {"step": 5000, "source_checkpoint_sha256": "ui-fixture"}})
            emit(root / ("geometry_" + arm + ".json"), {"regions": {"central": {"static_nearer_than_5m_alpha_t": 0.}}})
        build(root)
        record = local_html_check(root, json.loads((root / "paired_scores.json").read_bytes()))
        extension = None
        if (REPORT / "extension_contract.json").is_file():
            remote_fixture = ROOT / "tmp/extension20_browser_fixture"
            for name in ("index.html", "paired_scores.json"):
                (root / name).write_bytes(read_remote(remote_fixture / name))
            evidence = json.loads((REPORT / "extension20_cpu.json").read_bytes())
            assert sha256((root / "index.html").read_bytes()).hexdigest() == evidence["test_viewer_sha256"]
            data = json.loads((root / "paired_scores.json").read_bytes())
            assert data["step"] == 20000 and data["reference_step"] == 10000
            extension = local_html_check(root, data)
    emit(REPORT / "browser_preflight.json", {"landing": "real launch page; all links resolved at three widths", "fixture_browser": record,
             "review_transfer_test": "one existing 10K control image transferred to a temporary directory on D: and decoded",
             "test_control_png_sha256": digest, "extension_fixture_browser": extension, "fixture_used_for_quality_assessment": False,
             "landing_html_sha256": sha256((REPORT / "index.html").read_bytes()).hexdigest()})
    print("PASS_LOCAL_REVIEW_PREFLIGHT")


if __name__ == "__main__":
    main()
