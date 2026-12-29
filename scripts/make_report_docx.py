"""Convert report/实验报告.md into a formatted DOCX (via python-docx).

Supports: headings (#/##/###/####), paragraphs, bullet/numbered lists, tables,
code blocks, inline **bold**, and images with captions.
Run with the bundled workspace Python (python-docx available in project venv too).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "实验报告.md"
DST = ROOT / "report" / "审计领域RAG系统实验报告.docx"
if len(sys.argv) >= 3:
    SRC = Path(sys.argv[1])
    DST = Path(sys.argv[2])


def set_cjk_font(run, font_name="宋体", size=None, bold=None):
    from docx.oxml.ns import qn
    from docx.shared import Pt
    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def add_runs(paragraph, text, size=10.5, bold_default=False):
    """Add text with **bold** and `code` inline markup."""
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            inner = part[2:-2]
            # bold text may still contain inline code markers
            inner = inner.replace("`", "")
            run = paragraph.add_run(inner)
            set_cjk_font(run, size=size, bold=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = _pt(size - 1)
        else:
            run = paragraph.add_run(part)
            set_cjk_font(run, size=size, bold=bold_default)


def _pt(x):
    from docx.shared import Pt
    return Pt(x)


def convert():
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    doc = Document()
    # page setup
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    # default style
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)

    def is_table_line(s):
        return s.strip().startswith("|") and s.strip().endswith("|")

    while i < n:
        line = lines[i]
        s = line.rstrip()

        # code block
        if s.strip().startswith("```"):
            code = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            run = p.add_run("\n".join(code))
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
            # shading
            pPr = p._element.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "F2F2F2")
            shd.set(qn("w:val"), "clear")
            pPr.append(shd)
            continue

        # table (consecutive | lines)
        if is_table_line(s):
            rows = []
            while i < n and is_table_line(lines[i].strip()):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=ncol)
                table.style = "Table Grid"
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                for ri, r in enumerate(rows):
                    for ci in range(ncol):
                        cell = table.cell(ri, ci)
                        cell.text = ""
                        para = cell.paragraphs[0]
                        txt = r[ci] if ci < len(r) else ""
                        add_runs(para, txt, size=9, bold_default=(ri == 0))
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            txt = m.group(2).strip()
            h = doc.add_heading(level=0 if level == 1 else level - 1)
            run = h.add_run(txt)
            set_cjk_font(run, font_name="黑体", size={1: 20, 2: 15, 3: 13, 4: 11.5}[level],
                         bold=True)
            run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            if level == 1:
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue

        # image
        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", s.strip())
        if m:
            img = (ROOT / "report" / m.group(1)).resolve()
            if img.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img), width=Cm(15.5))
            i += 1
            continue

        # horizontal rule
        if s.strip() == "---":
            i += 1
            continue

        # blockquote
        if s.strip().startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            add_runs(p, s.strip()[1:].strip(), size=9.5)
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            i += 1
            continue

        # list items
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", s)
        if m:
            indent = len(m.group(1))
            if m.group(2) in ("-", "*"):
                try:
                    p = doc.add_paragraph(style="List Bullet")
                except Exception:
                    p = doc.add_paragraph()
                body = m.group(3)
            else:
                # manual numbering so each list restarts at 1 within its block
                p = doc.add_paragraph()
                number = int(m.group(2).rstrip("."))
                body = f"{number}. {m.group(3)}"
            p.paragraph_format.left_indent = Cm(0.6 + 0.4 * indent)
            add_runs(p, body)
            i += 1
            continue

        # empty line
        if not s.strip():
            i += 1
            continue

        # caption line (italic *...*)
        if s.strip().startswith("*") and s.strip().endswith("*") and len(s.strip()) > 3:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(s.strip().strip("*"))
            set_cjk_font(run, size=9, bold=False)
            run.font.italic = True
            i += 1
            continue

        # normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        p.paragraph_format.line_spacing = 1.3
        add_runs(p, s.strip())
        i += 1

    # footer page numbers
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    fldChar = OxmlElement("w:fldChar")
    fldChar.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar)
    run._r.append(instr)
    run._r.append(fldChar2)

    DST.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DST))
    print("saved", DST)


if __name__ == "__main__":
    convert()
