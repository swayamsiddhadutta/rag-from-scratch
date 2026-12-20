"""Download the Constitution of India (English) PDF into this folder.

Usage:
    python data/download.py            # uses the default official URL
    python data/download.py <url>      # use another copy of the PDF

The PDF is git-ignored so the repo stays small.
"""
import sys
import urllib.request
from pathlib import Path

# Official English text, Lok Sabha (Parliament of India) Digital Library.
DEFAULT_URL = (
    "https://eparlib.sansad.in/bitstream/123456789/2982247/1/"
    "29-05-27_Constitution_English_Final.pdf"
)
OUT = Path(__file__).parent / "constitution_of_india.pdf"


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    if OUT.exists():
        print(f"Already downloaded: {OUT}")
        return
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "rag-from-scratch"})
    with urllib.request.urlopen(req) as resp, open(OUT, "wb") as f:
        f.write(resp.read())
    if OUT.read_bytes()[:4] != b"%PDF":
        OUT.unlink()
        sys.exit("Downloaded file is not a PDF. Pass another URL.")
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
