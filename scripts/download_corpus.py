"""Download public audit-domain corpus (CICPA audit standards PDFs).

Sources (all public, official):
  - CICPA notice 2023-04-10: 34 application guides (application guidelines) PDFs
  - CICPA notice 2023-01-03: audit standards 1211/1321 PDFs + zip bundle of 23 standards

Output: data/raw/pdf/*.pdf (59 PDFs: 34 guides + 2 revised standards + 23 from zip)
        + data/raw/manifest.json (per-PDF source URL, file path, bytes and SHA-256)

Run:
  python scripts/download_corpus.py              # idempotent: skip files already present
  python scripts/download_corpus.py --overwrite  # force re-download and re-extract
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PDF_DIR = RAW / "pdf"
MD_DIR = RAW / "md"
DOCX_DIR = RAW / "docx"
TABLE_DIR = RAW / "table"
SCAN_DIR = RAW / "scan"
ZIP_DIR = RAW / "zips"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"

NOTICE_PAGES = [
    # (page url, label)
    ("https://www.cicpa.org.cn/xxfb/tzgg/202304/t20230410_64066.html", "2023应用指南34项"),
    ("https://www.cicpa.org.cn/xxfb/tzgg/202301/t20230103_63902.html", "2023修订准则25项"),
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
    txt = html_lib.unescape(txt)
    txt = re.sub(r"[ \t ]+", " ", txt)
    txt = re.sub(r"\n\s*\n+", "\n", txt)
    return txt.strip()


def clean_anchor_text(label: str) -> str:
    txt = re.sub(r"<[^>]+>", "", label)
    txt = html_lib.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def extract_attachments(page_html: str, base: str) -> list[tuple[str, str]]:
    """Return deduplicated list of (url, title) from a CICPA notice page.

    CICPA pages often render two <a> tags pointing to the same PDF: one contains
    only the index ("1.") and the next contains the full title, with nested spans.
    We group by URL and pick the longest cleaned anchor text as the title.
    """
    by_url: dict[str, str] = {}
    order: list[str] = []
    for m in re.finditer(
        r'<a\b[^>]*\bhref=["\']([^"\']+\.(?:pdf|doc|docx|zip|rar|7z))["\'][^>]*>(.*?)</a>',
        page_html,
        re.I | re.S,
    ):
        href, label = m.group(1), m.group(2)
        title = clean_anchor_text(label)
        url = urllib.parse.urljoin(base, href)
        if url not in by_url:
            by_url[url] = title
            order.append(url)
        elif len(title) > len(by_url[url]):
            by_url[url] = title
    return [(u, by_url[u]) for u in order]


def slugify(title: str, fallback: str) -> str:
    t = re.sub(r'[\\/:*?"<>|]', "_", title)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 80:
        t = t[:80]
    t = t.strip(" ._")
    return t or fallback


def decode_zip_member_name(zinfo: zipfile.ZipInfo) -> str:
    """Decode zip entry name (handle Windows GBK zips without UTF-8 flag)."""
    name = zinfo.filename
    if not (zinfo.flag_bits & 0x800):
        try:
            raw = name.encode("cp437")
            try:
                return raw.decode("gbk")
            except UnicodeDecodeError:
                return name
        except UnicodeEncodeError:
            return name
    return name


def safe_pdf_member_basename(member_name: str) -> str | None:
    """Return safe file basename for a zip entry if it is a PDF to keep, else None."""
    norm = member_name.replace("\\", "/")
    if "__MACOSX" in norm or norm.endswith("/"):
        return None
    base = norm.rsplit("/", 1)[-1]
    if not base.lower().endswith(".pdf") or base.startswith("."):
        return None
    return base


def extract_zip_pdfs(zip_path: Path, pdf_dir: Path, overwrite: bool = False) -> list[tuple[Path, str]]:
    """Extract .pdf members from a zip archive into pdf_dir safely.

    Returns list of (extracted_or_existing_pdf_path, member_name). Only the file
    basename is used (prevents Zip Slip path traversal); __MACOSX entries skipped.
    """
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out: list[tuple[Path, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        for zinfo in zf.infolist():
            if zinfo.is_dir():
                continue
            member_name = decode_zip_member_name(zinfo)
            base = safe_pdf_member_basename(member_name)
            if base is None:
                continue
            dest = pdf_dir / base
            if not (dest.exists() and dest.stat().st_size > 1000 and not overwrite):
                dest.write_bytes(zf.read(zinfo))
            out.append((dest, member_name))
    return out


def safe_download(url: str, dest: Path, overwrite: bool = False) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000 and not overwrite:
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


def _pdf_entry(dest: Path, title: str, url: str, page_url: str, label: str) -> dict:
    return {
        "title": title,
        "source_url": url,
        "notice_page": page_url,
        "notice_label": label,
        "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "bytes": dest.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Download CICPA audit standards corpus (59 PDFs)")
    ap.add_argument("--overwrite", action="store_true", help="re-download and overwrite existing files")
    args = ap.parse_args()

    for d in (PDF_DIR, MD_DIR, DOCX_DIR, TABLE_DIR, SCAN_DIR, ZIP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    pdf_entries: dict[str, dict] = {}
    for page_url, label in NOTICE_PAGES:
        print(f"== notice: {label} {page_url}")
        page_html = fetch(page_url).decode("utf-8", "ignore")
        atts = extract_attachments(page_html, page_url)
        print(f"   unique attachments: {len(atts)}")
        for i, (url, title) in enumerate(atts, 1):
            ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
            if ext == ".pdf":
                name = slugify(title, f"{label}_{i}") + ".pdf"
                dest = PDF_DIR / name
                ok = safe_download(url, dest, overwrite=args.overwrite)
                print(f"   [{'OK' if ok else 'NO'}] {name}")
                if ok:
                    pdf_entries[dest.name] = _pdf_entry(dest, title, url, page_url, label)
            elif ext == ".zip":
                name = slugify(title, f"{label}_{i}") + ".zip"
                dest = ZIP_DIR / name
                ok = safe_download(url, dest, overwrite=args.overwrite)
                print(f"   [{'ZIP' if ok else 'NO'}] {name}")
                if ok:
                    extracted = extract_zip_pdfs(dest, PDF_DIR, overwrite=args.overwrite)
                    print(f"   [ZIP] extracted {len(extracted)} PDFs into {PDF_DIR}")
                    for pdf_path, member_name in extracted:
                        member_title = Path(member_name).stem
                        pdf_entries[pdf_path.name] = _pdf_entry(
                            pdf_path, member_title, f"{url}#{member_name}", page_url, label
                        )
            time.sleep(0.2)

    ordered = [pdf_entries[k] for k in sorted(pdf_entries)]
    (RAW / "manifest.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n== DONE: {len(ordered)} PDF files in manifest -> {RAW / 'manifest.json'}")
    if len(ordered) < 59:
        print(f"[WARN] expected at least 59 PDFs (34 guides + 25 standards), got {len(ordered)}")


if __name__ == "__main__":
    main()
