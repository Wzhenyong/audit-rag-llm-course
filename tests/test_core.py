"""Unit tests for pure functions (stdlib unittest, no GPU/model required).

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.chunk import split_sentences, _recursive_split  # noqa: E402
from src.evaluate import chunk_matches_quote, norm_ws  # noqa: E402
from src.generate import check_citations, Citation  # noqa: E402
from src.index import rrf_fuse  # noqa: E402
from download_corpus import extract_attachments, slugify, safe_pdf_member_basename  # noqa: E402
from verify_sha256 import verify_entries  # noqa: E402


class TestRRF(unittest.TestCase):
    def test_rrf_fuse_order(self):
        fused = rrf_fuse([[(1, 0.9), (2, 0.8)], [(2, 0.9), (3, 0.8)]], rrf_k=60)
        self.assertEqual(fused[0][0], 2)          # appears in both lists
        self.assertAlmostEqual(fused[0][1], 1 / 62 + 1 / 61, places=6)
        self.assertEqual(len(fused), 3)

    def test_rrf_empty(self):
        self.assertEqual(rrf_fuse([]), [])


class TestCitations(unittest.TestCase):
    def test_valid_and_invalid_labels(self):
        c = Citation(label="S1", chunk_id="c1", title="t", section_path="", page=1, text="x")
        cc = check_citations("结论[S1]，另见[S2]", [c])
        self.assertEqual(cc["n_citations"], 2)
        self.assertEqual(cc["n_valid"], 1)
        self.assertEqual(cc["n_invalid"], 1)
        self.assertAlmostEqual(cc["citation_precision"], 0.5)

    def test_no_citations(self):
        cc = check_citations("没有引用", [])
        self.assertFalse(cc["has_any_citation"])
        self.assertEqual(cc["n_citations"], 0)


class TestQuoteMatch(unittest.TestCase):
    def test_exact_and_whitespace(self):
        self.assertTrue(chunk_matches_quote("第一条 本准则自 2023 年 7 月 1 日起施行。", "本准则自2023年7月1日起施行"))
        self.assertTrue(chunk_matches_quote("abcdef" * 20, "abcdef" * 20))

    def test_non_match(self):
        self.assertFalse(chunk_matches_quote("完全不同的文本", "分析程序是指通过分析不同财务数据"))


class TestChunking(unittest.TestCase):
    def test_split_sentences(self):
        s = "第一条 定义。第二条 要求；第三条 附则"
        parts = split_sentences(s)
        self.assertEqual(len(parts), 3)

    def test_recursive_respects_size(self):
        text = "。".join(["这是一个测试句子"] * 100)
        chunks = _recursive_split(text, 100, 0)
        self.assertTrue(all(len(c) <= 120 for c in chunks))
        self.assertGreater(len(chunks), 1)

    def test_overlap_added(self):
        text = "。".join(["甲乙丙丁戊己庚辛"] * 40)
        chunks = _recursive_split(text, 80, 20)
        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks[1]), 80 + 20)


class TestCorpusDownload(unittest.TestCase):
    def test_extract_attachments_dedup_and_full_title(self):
        html = (
            '<p><a href="./W01.pdf">1.</a>'
            '<a href="./W01.pdf">《中国注册会计师审计准则第<span>1101</span>号》应用指南</a></p>'
            '<p><a href="./W01.pdf">《重复链接不应重复计入》</a></p>'
            '<p><a href="./W02.zip">3.23项准则打包</a></p>'
        )
        atts = extract_attachments(html, "https://www.cicpa.org.cn/xxfb/tzgg/202304/t.html")
        self.assertEqual(len(atts), 2)
        self.assertEqual(atts[0][0], "https://www.cicpa.org.cn/xxfb/tzgg/202304/W01.pdf")
        self.assertEqual(atts[0][1], "《中国注册会计师审计准则第1101号》应用指南")
        self.assertEqual(atts[1][1], "3.23项准则打包")

    def test_slugify_and_zip_member_safety(self):
        self.assertEqual(slugify('a/b:c*d?e"f.pdf', "x"), "a_b_c_d_e_f.pdf")
        self.assertEqual(safe_pdf_member_basename("../evil.pdf"), "evil.pdf")
        self.assertEqual(safe_pdf_member_basename("dir/sub/../inner.pdf"), "inner.pdf")
        self.assertIsNone(safe_pdf_member_basename("__MACOSX/._1.pdf"))
        self.assertIsNone(safe_pdf_member_basename("说明.txt"))
        self.assertEqual(safe_pdf_member_basename("准则/3.1.第1101号.pdf"), "3.1.第1101号.pdf")


class TestVerifySha(unittest.TestCase):
    def test_verify_entries(self):
        content = b"hello rag"
        digest = hashlib.sha256(content).hexdigest()
        # README.md exists in project root; verify real digest path and missing path
        real_sha = hashlib.sha256((ROOT / "README.md").read_bytes()).hexdigest()
        self.assertTrue(content and digest)  # keep hashlib import meaningful
        ok, mismatch, missing = verify_entries(ROOT, {
            "README.md": real_sha,
            "__nonexistent_file_for_test__.txt": real_sha,
        })
        self.assertEqual(ok, ["README.md"])
        self.assertEqual(missing, ["__nonexistent_file_for_test__.txt"])
        self.assertEqual(mismatch, [])
        ok2, mm2, _ = verify_entries(ROOT, {"README.md": "0" * 64})
        self.assertEqual((ok2, mm2), ([], ["README.md"]))
        lf_bytes = b"a = 1\nb = 2\n"
        png_lf = b"\x89PNG\r\n\x1a\nabc\n"
        fake_files = {
            "demo.py": lf_bytes.replace(b"\n", b"\r\n"),  # CRLF checkout of LF text
            "demo.png": png_lf.replace(b"\n", b"\r\n"),    # binary containing CRLF
        }
        with mock.patch.object(Path, "is_file", autospec=True,
                               side_effect=lambda p: Path(p).name in fake_files), \
             mock.patch.object(Path, "read_bytes", autospec=True,
                               side_effect=lambda p: fake_files[Path(p).name]):
            expected_lf = hashlib.sha256(lf_bytes).hexdigest()
            ok3, mm3, _ = verify_entries(ROOT, {"demo.py": expected_lf})
            self.assertEqual((ok3, mm3), (["demo.py"], []))
            png_norm_sha = hashlib.sha256(png_lf).hexdigest()
            ok4, mm4, _ = verify_entries(ROOT, {"demo.png": png_norm_sha})
            self.assertEqual((ok4, mm4), ([], ["demo.png"]))  # binary never normalized


if __name__ == "__main__":
    unittest.main()
