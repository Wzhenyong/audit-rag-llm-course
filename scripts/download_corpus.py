"""Download public audit-domain corpus (CICPA audit standards PDFs).

Sources (all public, official):
  - CICPA notice 2023-04-10: 34 application guides (application guidelines) PDFs
  - CICPA notice 2023-01-03: audit standards (1211, 1321) + zip bundle of 23 standards
Run: python scripts/download_corpus.py
Output: data/raw/pdf/*.pdf + data/raw/manifest.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PDF_DIR = RAW / "pdf"
MD_DIR = RAW / "md"
DOCX_DIR = RAW / "docx"
TABLE_DIR = RAW / "table"
SCAN_DIR = RAW / "scan"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"

NOTICE_PAGES = [
    # (page url, label)
    ("https://www.cicpa.org.cn/xxfb/tzgg/202304/t20230410_64066.html", "2023应用指南34项"),
    ("https://www.cicpa.org.cn/xxfb/tzgg/202301/t20230103_63902.html", "2023修订准则25项"),
]

PAGE_HEADERS = [
    "中国注册会计师审计准则",
    "应用指南",
    "第1101号",
]


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<script.*?</script>", " ", html)
    html = re.sub(r"(?is)<style.*?</style>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>", "\n", html)
    html = re.sub(r"(?is)</p>", "\n", html)
    txt = re.sub(r"(?is)<[^>]+>", " ", html)
    import html as H

    txt = H.unescape(txt)
    txt = re.sub(r"[ \t\u00a0]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    return txt.strip()


def extract_attachments(page_html: str, base: str) -> list[tuple[str, str]]:
    """Return list of (attachment_url, title) from a CICPA notice page."""
    import urllib.parse

    out = []
    for m in re.finditer(
        r'<a[^>]+href="([^"]+\.(?:pdf|doc|docx|zip|rar|7z))"[^>]*>(.*?)</a>',
        page_html,
        re.I | re.S,
    ):
        href, label = m.group(1), m.group(2)
        title = re.sub(r"<[^>]+>", "", label)
        title = re.sub(r"\s+", " ", title).strip()
        url = urllib.parse.urljoin(base, href)
        out.append((url, title))
    return out


def slugify(title: str, fallback: str) -> str:
    t = re.sub(r'[\\/:*?"<>|]', "_", title)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 80:
        t = t[:80]
    t = t.strip(" ._")
    return t or fallback


def safe_download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        data = fetch(url, timeout=120)
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {url}: {type(e).__name__}: {e}")
        return False
    if len(data) < 1000:
        print(f"  SMALL ({len(data)}B) {url}")
        return False
    dest.write_bytes(data)
    return True


def main() -> None:
    for d in (PDF_DIR, MD_DIR, DOCX_DIR, TABLE_DIR, SCAN_DIR):
        d.mkdir(parents=True, exist_ok=True)
    manifest = []
    for page_url, label in NOTICE_PAGES:
        print(f"== notice: {label} {page_url}")
        page_html = fetch(page_url).decode("utf-8", "ignore")
        atts = extract_attachments(page_html, page_url)
        print(f"   attachments: {len(atts)}")
        for i, (url, title) in enumerate(atts, 1):
            ext = Path(url).suffix.lower()
            # only PDFs and zips here; zip handled separately
            if ext == ".pdf":
                name = slugify(title, f"{label}_{i}") + ".pdf"
                dest = PDF_DIR / name
                ok = safe_download(url, dest)
                print(f"   [{'OK' if ok else 'NO'}] {name}")
                if ok:
                    manifest.append(
                        {
                            "title": title,
                            "source_url": url,
                            "notice_page": page_url,
                            "notice_label": label,
                            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                            "bytes": dest.stat().st_size,
                        }
                    )
            elif ext == ".zip":
                name = slugify(title, f"{label}_{i}") + ".zip"
                dest = RAW / "zips" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                ok = safe_download(url, dest)
                print(f"   [{'ZIP' if ok else 'NO'}] {name}")
                if ok:
                    manifest.append(
                        {
                            "title": title,
                            "source_url": url,
                            "notice_page": page_url,
                            "notice_label": label,
                            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                            "bytes": dest.stat().st_size,
                            "kind": "zip",
                        }
                    )
            time.sleep(0.3)

    (RAW / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n== DONE: {len(manifest)} files in manifest")
    zips = [m for m in manifest if m.get("kind") == "zip"]
    if zips:
        print("Zips downloaded:", [z["file"] for z in zips])


if __name__ == "__main__":
    main()
