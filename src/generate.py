"""Prompt construction + answer generation + citation verification (flows #8, #9)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLMClient
from .retrieval import Hit

SYSTEM_PROMPT = (
    "你是一名严谨的审计领域专家助手。你必须只依据给定的【参考资料】回答问题，"
    "不得引用资料之外的知识，也不得编造事实或条文。"
    "当参考资料不足以回答问题时，必须明确说明“根据现有资料无法回答”，并简要说明缺少什么信息。"
    "回答中每一个关键结论后面都要用 [S1]、[S2] 这样的编号标注它依据的资料片段。"
    "输出使用中文，结构清晰。"
)

USER_TEMPLATE = """【参考资料】
{context}

【问题】
{question}

【回答要求】
1. 只依据上面给出的参考资料作答，不得使用资料之外的信息。
2. 每个结论后用 [S编号] 标注来源；只使用上面出现过的编号。
3. 若参考资料不足以支持回答，请直接回答“根据现有资料无法回答”，不要猜测。
4. 先给结论，再给依据；如引用多条资料，请分别标注。

【回答】
"""

REFUSAL_PHRASE = "根据现有资料无法回答"

SYSTEM_PROMPT_NO_CONSTRAINT = "你是一名审计领域专家助手。"

# Clean "no citation instruction" ablation: keeps the refusal rule and the
# "only use provided material" constraint, only removes the [S#] marking demand.
SYSTEM_PROMPT_NO_CITE = (
    "你是一名严谨的审计领域专家助手。你必须只依据给定的【参考资料】回答问题，"
    "不得引用资料之外的知识，也不得编造事实或条文。"
    "当参考资料不足以回答问题时，必须明确说明“根据现有资料无法回答”，并简要说明缺少什么信息。"
    "输出使用中文，结构清晰。"
)

USER_TEMPLATE_NO_CITE = """【参考资料】
{context}

【问题】
{question}

【回答要求】
1. 只依据上面给出的参考资料作答，不得使用资料之外的信息。
2. 若参考资料不足以支持回答，请直接回答“根据现有资料无法回答”，不要猜测。
3. 先给结论，再给依据。

【回答】
"""

# System prompt used in the "no refusal" ablation: reference material is still
# provided, but the model is not told to abstain when it is insufficient.
SYSTEM_PROMPT_NO_REFUSAL = (
    "你是一名严谨的审计领域专家助手。你必须只依据给定的【参考资料】回答问题，"
    "不得引用资料之外的知识，也不得编造事实或条文。"
    "回答中每一个关键结论后面都要用 [S1]、[S2] 这样的编号标注它依据的资料片段。"
    "输出使用中文，结构清晰。"
)

USER_TEMPLATE_NO_REFUSAL = """【参考资料】
{context}

【问题】
{question}

【回答要求】
1. 只依据上面给出的参考资料作答，不得使用资料之外的信息。
2. 每个结论后用 [S编号] 标注来源；只使用上面出现过的编号。
3. 先给结论，再给依据；如引用多条资料，请分别标注。

【回答】
"""

# Prompt template used when the citation constraint is disabled (ablation).
USER_TEMPLATE_PLAIN = """【参考资料】
{context}

【问题】
{question}

【回答】
"""


@dataclass
class Citation:
    label: str          # S1, S2...
    chunk_id: str
    title: str
    section_path: str
    page: int
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    model: str = ""
    latency_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    citation_check: dict = field(default_factory=dict)
    raw_error: str = ""


def build_context(hits: list[Hit], max_context_chars: int = 6000) -> tuple[str, list[Citation]]:
    parts = []
    cits: list[Citation] = []
    used = 0
    for i, h in enumerate(hits, 1):
        label = f"S{i}"
        header = f"[{label}] 《{h.title}》"
        if h.section_path:
            header += f" · {h.section_path}"
        header += f" · 第{h.page}页"
        body = h.text.strip()
        block = f"{header}\n{body}"
        if used + len(block) > max_context_chars and parts:
            break
        parts.append(block)
        cits.append(Citation(label=label, chunk_id=h.chunk_id, title=h.title,
                             section_path=h.section_path, page=h.page, text=h.text))
        used += len(block)
    return "\n\n".join(parts), cits


def build_prompt(question: str, hits: list[Hit]) -> tuple[str, list[Citation]]:
    context, cits = build_context(hits)
    prompt = USER_TEMPLATE.format(context=context or "（无可用资料）", question=question)
    return prompt, cits


def check_citations(answer_text: str, citations: list[Citation]) -> dict:
    """Programmatic citation verification: are cited labels present? are they valid?"""
    cited = re.findall(r"\[S(\d+)\]", answer_text or "")
    cited_labels = [f"S{x}" for x in cited]
    valid = {c.label for c in citations}
    valid_cited = [l for l in cited_labels if l in valid]
    invalid_cited = [l for l in cited_labels if l not in valid]
    return {
        "n_citations": len(cited_labels),
        "n_valid": len(valid_cited),
        "n_invalid": len(invalid_cited),
        "citation_precision": (len(valid_cited) / len(cited_labels)) if cited_labels else 0.0,
        "has_any_citation": bool(cited_labels),
        "invalid_labels": invalid_cited,
    }


class Generator:
    def __init__(self, retriever, llm: LLMClient | None = None, top_k: int = 5,
                 threshold: float | None = None, use_citation_constraint: bool = True,
                 use_refusal: bool = True, max_context_chars: int = 6000):
        self.retriever = retriever
        self.llm = llm or LLMClient()
        self.top_k = top_k
        self.threshold = threshold
        self.use_citation_constraint = use_citation_constraint
        self.use_refusal = use_refusal
        self.max_context_chars = max_context_chars

    def answer(self, question: str, hits: list[Hit] | None = None, mode: str = "hybrid",
               use_rerank: bool = True, top_k: int | None = None) -> Answer:
        if hits is None:
            hits = self.retriever.retrieve(question, mode=mode, use_rerank=use_rerank, top_k=top_k or self.top_k)

        # refusal rule 1: no retrieval result
        if self.use_refusal and not hits:
            return Answer(question=question, answer=REFUSAL_PHRASE, hits=[], refused=True,
                          refusal_reason="no_retrieval", model=self.llm.model)

        # refusal rule 2: top rerank score below threshold
        if self.use_refusal and self.threshold is not None and hits:
            top_score = hits[0].rerank_score if hits[0].rerank_score is not None else hits[0].score
            if top_score is not None and top_score < self.threshold:
                return Answer(question=question, answer=REFUSAL_PHRASE, hits=hits, refused=True,
                              refusal_reason=f"low_score:{top_score:.3f}<{self.threshold}", model=self.llm.model)

        if self.use_citation_constraint:
            if self.use_refusal:
                prompt, cits = build_prompt(question, hits)
                system = SYSTEM_PROMPT
            else:
                context, cits = build_context(hits)
                prompt = USER_TEMPLATE_NO_REFUSAL.format(context=context or "（无可用资料）", question=question)
                system = SYSTEM_PROMPT_NO_REFUSAL
        else:
            # ablation: no [S#] citation instruction, but refusal rules stay intact
            context, cits = build_context(hits)
            prompt = USER_TEMPLATE_NO_CITE.format(context=context or "（无可用资料）", question=question)
            system = SYSTEM_PROMPT_NO_CITE

        res = self.llm.complete(prompt, system=system)
        ans_text = res.text.strip()
        refused = REFUSAL_PHRASE in ans_text
        if self.use_refusal and not res.error and REFUSAL_PHRASE in ans_text:
            refused = True
        check = check_citations(ans_text, cits)
        return Answer(
            question=question, answer=ans_text, citations=cits, hits=hits,
            refused=refused, refusal_reason="llm_refusal" if refused else "",
            model=res.model, latency_sec=res.latency_sec,
            prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
            citation_check=check, raw_error=res.error,
        )


__all__ = ["Generator", "Answer", "Citation", "build_prompt", "check_citations", "REFUSAL_PHRASE"]
