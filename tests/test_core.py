"""Unit tests for pure functions (stdlib unittest, no GPU/model required).

Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunk import split_sentences, _recursive_split  # noqa: E402
from src.evaluate import chunk_matches_quote, norm_ws  # noqa: E402
from src.generate import check_citations, Citation  # noqa: E402
from src.index import rrf_fuse  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
