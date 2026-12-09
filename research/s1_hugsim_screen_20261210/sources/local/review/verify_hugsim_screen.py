"""Verify the HUGSIM-screened report and all its RGB comparisons in Chrome."""

from build_hugsim_screen import REPORT
import verify_capture_screen as browser


if __name__ == "__main__":
    browser.REPORT = REPORT
    browser.main()
