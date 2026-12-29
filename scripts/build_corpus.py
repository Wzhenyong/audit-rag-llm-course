"""Build the parsed + processed corpus and prepare the five-format test samples.

Outputs:
  data/processed/parsed/<doc_id>.json     (one per source document)
  data/processed/parse_quality.json       (per-doc parse quality stats)
  data/raw/md/        -- markdown samples (converted from selected standards)
  data/raw/docx/      -- Word sample built from a standard
  data/raw/table/     -- CSV table samples (financial statement style)
  data/raw/scan/      -- scanned PDF sample (rendered image-only PDF) for OCR flow
Run: python scripts/build_corpus.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.parse import parse_file, save_parsed, clean_text, ParsedDoc, Block  # noqa: E402
from src.config import PDF_DIR, MD_DIR, DOCX_DIR, TABLE_DIR, SCAN_DIR, PROCESSED_DIR  # noqa: E402


def build_md_samples(pdf_files: list[Path]) -> None:
    """Convert some standards to Markdown (flow #2 markdown path)."""
    import pymupdf

    MD_DIR.mkdir(parents=True, exist_ok=True)
    for p in pdf_files:
        doc = pymupdf.open(str(p))
        out = []
        for page in doc:
            txt = page.get_text("text")
            if not txt.strip():
                continue
            for ln in txt.splitlines():
                s = ln.strip()
                if not s:
                    continue
                if re.match(r"^第[一二三四五六七八九十百零〇\d]+[章节]", s):
                    out.append(f"\n## {s}\n")
                elif re.match(r"^第[一二三四五六七八九十百零〇\d]+条", s):
                    out.append(f"\n{s}\n")
                else:
                    out.append(s)
        doc.close()
        # clean each paragraph separately, then re-join with structure preserved
        md_lines = []
        for line in out:
            s = line.strip()
            if not s:
                continue
            if s.startswith("## "):
                md_lines.append("\n" + s + "\n")
            else:
                md_lines.append(clean_text(s) + "\n")
        (MD_DIR / (p.stem[:60] + ".md")).write_text("".join(md_lines), encoding="utf-8")


def build_docx_sample() -> None:
    from docx import Document

    DOCX_DIR.mkdir(parents=True, exist_ok=True)
    d = Document()
    d.add_heading("审计工作底稿编制示例（课程样例）", level=0)
    d.add_heading("一、审计证据与底稿要求", level=1)
    d.add_paragraph("审计工作底稿，是指注册会计师对制定的审计计划、实施的审计程序、获取的相关审计证据，以及得出的审计结论作出的记录。")
    d.add_paragraph("注册会计师应当及时编制审计工作底稿，以实现下列目的：（一）提供充分、适当的记录，作为出具审计报告的基础；（二）提供证据，证明其按照中国注册会计师审计准则的规定执行了审计工作。")
    d.add_heading("二、函证程序要点", level=1)
    d.add_paragraph("函证，是指注册会计师直接从第三方获取书面答复以作为审计证据的过程，书面答复可以采用纸质、电子或其他介质等形式。")
    t = d.add_table(rows=4, cols=3)
    rows = [
        ["项目", "本期金额（万元）", "上期金额（万元）"],
        ["货币资金", "8,200", "6,500"],
        ["应收账款", "12,400", "9,100"],
        ["存货", "5,300", "4,800"],
    ]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            t.cell(i, j).text = v
    d.save(DOCX_DIR / "审计工作底稿编制示例.docx")
    # also plain markdown with a table
    md = """# 审计报告要素示例（课程样例）

## 一、审计意见段
注册会计师应当对财务报表是否在所有重大方面按照适用的财务报告编制基础编制发表审计意见。

## 二、关键数据表
| 项目 | 本期金额（万元） | 上期金额（万元） |
| --- | --- | --- |
| 营业收入 | 126,000 | 108,000 |
| 净利润 | 9,600 | 8,400 |
| 经营活动现金流量净额 | 5,200 | 7,100 |
| 资产负债率 | 72% | 63% |

## 三、审计结论
基于已执行的审计工作，注册会计师认为上述数据在所有重大方面公允反映了被审计单位的财务状况。
"""
    (MD_DIR / "审计报告要素示例.md").write_text(md, encoding="utf-8")


def build_table_samples() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv = """项目,本期金额（万元）,上期金额（万元）,变动幅度
营业收入,126000,108000,16.67%
净利润,9600,8400,14.29%
经营活动现金流量净额,5200,7100,-26.76%
应收账款,12400,9100,36.26%
存货,5300,4800,10.42%
资产负债率,72%,63%,9个百分点
"""
    (TABLE_DIR / "资产负债表关键指标.csv").write_text(csv, encoding="utf-8")
    md = """# 审计准则条款对照表（样例）

| 准则编号 | 准则名称 | 核心关注点 |
| --- | --- | --- |
| 1101 | 注册会计师的总体目标和审计工作的基本要求 | 保持职业怀疑、合理保证 |
| 1141 | 财务报表审计中与舞弊相关的责任 | 舞弊风险评估与应对 |
| 1301 | 审计证据 | 充分性和适当性 |
| 1312 | 函证 | 第三方书面答复 |
| 1313 | 分析程序 | 财务数据内在关系 |
| 1314 | 审计抽样 | 样本设计与评价 |
| 1324 | 持续经营 | 重大不确定性评估 |
"""
    (TABLE_DIR / "审计准则条款对照表.md").write_text(md, encoding="utf-8")


def build_scan_sample(pdf_files: list[Path]) -> None:
    """Render the first 2 pages of a standard to PNG and save as image-only PDF."""
    import pymupdf

    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    src = pdf_files[0]
    doc = pymupdf.open(str(src))
    out = pymupdf.open()
    for i in range(min(2, doc.page_count)):
        pix = doc[i].get_pixmap(dpi=150)
        img = out.new_page(width=pix.width, height=pix.height)
        img.insert_image(img.rect, pixmap=pix)
    out.save(SCAN_DIR / "扫描件_审计准则样页.pdf")
    doc.close()
    out.close()


def main() -> None:
    pdfs = sorted(PDF_DIR.glob("*.pdf"), key=lambda p: p.name)
    print(f"PDF sources: {len(pdfs)}")
    # markdown conversions (first 8 PDFs as samples) + docx + table + scan
    build_md_samples(pdfs[:8])
    build_docx_sample()
    build_table_samples()
    build_scan_sample(pdfs)

    # parse every source
    all_files: list[Path] = list(pdfs) + sorted(MD_DIR.glob("*.md")) + sorted(DOCX_DIR.glob("*.docx")) + sorted(TABLE_DIR.glob("*.csv")) + sorted(TABLE_DIR.glob("*.md")) + sorted(SCAN_DIR.glob("*.pdf"))
    # avoid double counting MD/TABLE md that overlap naming
    seen = set()
    quality = []
    for p in all_files:
        try:
            pd = parse_file(p)
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {p.name}: {type(e).__name__}: {e}")
            continue
        if pd.doc_id in seen:
            continue
        seen.add(pd.doc_id)
        save_parsed(pd)
        qt = {
            "doc_id": pd.doc_id,
            "title": pd.title,
            "fmt": pd.fmt,
            "n_blocks": len(pd.blocks),
            "n_tables": sum(1 for b in pd.blocks if b.kind == "table"),
            "n_headings": sum(1 for b in pd.blocks if b.kind == "heading"),
            "chars": sum(len(b.text) for b in pd.blocks),
            "meta": pd.meta,
        }
        quality.append(qt)
        print(f"  parsed {p.name[:50]:50s} blocks={qt['n_blocks']:4d} chars={qt['chars']:7d} tables={qt['n_tables']}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "parse_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"total docs parsed: {len(quality)}")


if __name__ == "__main__":
    main()
