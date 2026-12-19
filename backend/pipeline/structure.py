"""Content structuring: OCR output -> report draft.

Default path is deterministic and offline: it never adds words that are not in
the OCR output. An optional LLM pass may reorganise the same text, and every
number it returns is checked against the OCR text before it is kept.
"""
from __future__ import annotations

import json
import os
import re
from typing import List

UNREADABLE = "[غير واضح]"

AR_MONTHS = {
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5, "يونيو": 6,
    "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10,
    "نوفمبر": 11, "ديسمبر": 12,
}
EN_MONTHS = {
    m.lower(): i + 1
    for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]
    )
}
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_digits(text: str) -> str:
    return (text or "").translate(_DIGITS)


def find_date(text: str):
    """Return an ISO date found in the text, or None."""
    t = normalize_digits(text or "")
    for m in re.finditer(r"\b(20\d{2})[-/\.](\d{1,2})[-/\.](\d{1,2})\b", t):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    for m in re.finditer(r"\b(\d{1,2})[-/\.](\d{1,2})[-/\.](20\d{2})\b", t):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    for name, mo in AR_MONTHS.items():
        m = re.search(rf"\b(\d{{1,2}})\s+{name}\s+(20\d{{2}})", t)
        if m:
            return f"{int(m.group(2)):04d}-{mo:02d}-{int(m.group(1)):02d}"
    for name, mo in EN_MONTHS.items():
        m = re.search(rf"\b(\d{{1,2}})\s+{name}\s+(20\d{{2}})", t, re.I)
        if m:
            return f"{int(m.group(2)):04d}-{mo:02d}-{int(m.group(1)):02d}"
        m = re.search(rf"\b{name}\s+(\d{{1,2}}),?\s+(20\d{{2}})", t, re.I)
        if m:
            return f"{int(m.group(2)):04d}-{mo:02d}-{int(m.group(1)):02d}"
    return None


def _numbers(text: str):
    return set(re.findall(r"\d+(?:[.,]\d+)*", normalize_digits(text or "")))


def build_draft(pages: List[dict], meta: dict | None = None) -> dict:
    """pages: list of PageOCR.to_dict() results, in reading order."""
    meta = dict(meta or {})
    all_text = "\n".join(
        [b["text"] for p in pages for b in p.get("blocks", [])]
        + [
            " | ".join(row)
            for p in pages
            for t in p.get("tables", [])
            for row in ([t.get("header") or []] + list(t.get("rows") or []))
        ]
    )

    title = (meta.get("title") or "").strip()
    if not title:
        # the first heading line is the document title, even if part of it is unreadable
        for want_heading in (True, False):
            for p in pages:
                for b in (p.get("blocks") or []):
                    text = (b.get("text") or "").strip()
                    if not text or len(text) > 90:
                        continue
                    if want_heading and b.get("kind") != "heading":
                        continue
                    if not want_heading and UNREADABLE in text:
                        continue
                    title = text
                    break
                if title:
                    break
            if title:
                break
    date_iso = meta.get("date") or find_date(all_text) or ""
    if not title:
        title = "تقرير ممسوح"

    sections: List[dict] = []
    current = {"heading": "", "paragraphs": [], "bullets": [], "tables": []}
    consumed_title = False
    for p in pages:
        blocks = p.get("blocks") or []
        for b in blocks:
            text = (b.get("text") or "").strip()
            if not text:
                continue
            if not consumed_title and not sections and not current["paragraphs"] and text == title:
                consumed_title = True
                continue
            if b.get("kind") == "heading" and len(text) <= 120:
                if current["paragraphs"] or current["bullets"] or current["tables"]:
                    sections.append(current)
                    current = {"heading": "", "paragraphs": [], "bullets": [], "tables": []}
                current["heading"] = text
            elif b.get("kind") == "bullet":
                current["bullets"].append(text)
            else:
                current["paragraphs"].append(text)
        for t in p.get("tables") or []:
            if t.get("rows") or t.get("header"):
                current["tables"].append({"header": t.get("header") or [], "rows": t.get("rows") or []})
    if current["paragraphs"] or current["bullets"] or current["tables"] or current["heading"]:
        sections.append(current)
    if not sections:
        sections = [{"heading": "النص المستخرج", "paragraphs": [all_text.strip() or UNREADABLE],
                     "bullets": [], "tables": []}]

    n_tables = sum(len(s["tables"]) for s in sections)
    n_rows = sum(len(t["rows"]) for s in sections for t in s["tables"])
    n_unreadable = all_text.count(UNREADABLE)
    mean_conf = round(sum(p.get("mean_conf", 0) for p in pages) / max(len(pages), 1), 1)

    summary = [
        f"عدد الصفحات: {len(pages)} — متوسط ثقة القراءة {mean_conf}%.",
        f"عدد الأقسام: {len(sections)} — عدد الجداول: {n_tables}"
        + (f" بإجمالي {n_rows} صفًا." if n_rows else "."),
    ]
    heads = [s["heading"] for s in sections if s["heading"]]
    if heads:
        summary.append("العناوين: " + " — ".join(heads[:6]))
    if mean_conf == 0:
        summary.append("قُرئت الصفحة بمزوّد رؤية بدون ثقة مقاسة: راجع كل رقم قبل التصدير.")
    if n_unreadable:
        word = "عنصر" if n_unreadable == 1 else ("عنصران" if n_unreadable == 2 else "عناصر")
        summary.append(f"{n_unreadable} {word} غير مقروء تم تعليمه {UNREADABLE} ويحتاج مراجعة قبل التصدير.")

    draft = {
        "title": title,
        "date": date_iso,
        "subtitle": meta.get("subtitle") or "",
        "author": meta.get("author") or "",
        "exec_summary": summary,
        "sections": sections,
        "stats": {
            "pages": len(pages),
            "tables": n_tables,
            "rows": n_rows,
            "unreadable": n_unreadable,
            "mean_conf": mean_conf,
        },
        "notes": [],
        "page_images": [p.get("image") for p in pages if p.get("image")],
    }

    if os.environ.get("LLM_API_KEY"):
        try:
            draft, report = llm_refine(draft, all_text)
            draft["notes"].extend(report)
        except Exception as exc:  # keep the deterministic draft
            draft["notes"].append(f"تعذر تحسين الصياغة بالـ LLM ({type(exc).__name__}); تم استخدام الترتيب الآلي.")
    return draft


LLM_PROMPT = """أنت محرر تقارير. ستحصل على نص مستخرج من صور صفحات (OCR) وقد يحتوي على [غير واضح].
أعد ترتيبه في تقرير منظم وأعد JSON فقط بهذا الشكل:
{"title":"...","exec_summary":["..."],"sections":[{"heading":"...","paragraphs":["..."],"bullets":["..."],"tables":[{"header":["..."],"rows":[["..."]]}]}]}
قواعد صارمة:
- لا تضف أي معلومة أو رقم أو اسم غير موجود في النص.
- لا تترجم ولا تعيد صياغة الأرقام أو المصطلحات التقنية.
- أي عنصر غير مقروء يبقى [غير واضح] كما هو.
- الملخص التنفيذي يلخص ما في النص فقط، بدون استنتاجات أو توصيات غير مذكورة.
- حافظ على الجداول كما هي.
"""


def llm_refine(draft: dict, source_text: str):
    """Optional: reorganise the OCR text with an OpenAI-compatible chat model."""
    import urllib.request

    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    key = os.environ["LLM_API_KEY"]
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": LLM_PROMPT},
            {"role": "user", "content": source_text[:12000]},
        ],
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.loads(r.read().decode())
    out = json.loads(body["choices"][0]["message"]["content"])
    notes = []
    draft = dict(draft)
    if out.get("title"):
        draft["title"] = str(out["title"])[:120]
    if isinstance(out.get("exec_summary"), list):
        draft["exec_summary"] = [str(x) for x in out["exec_summary"]][:6]
    if isinstance(out.get("sections"), list) and out["sections"]:
        clean = []
        for s in out["sections"]:
            clean.append(
                {
                    "heading": str(s.get("heading", ""))[:120],
                    "paragraphs": [str(x) for x in (s.get("paragraphs") or [])],
                    "bullets": [str(x) for x in (s.get("bullets") or [])],
                    "tables": [
                        {"header": [str(c) for c in (t.get("header") or [])],
                         "rows": [[str(c) for c in row] for row in (t.get("rows") or [])]}
                        for t in (s.get("tables") or [])
                    ],
                }
            )
        draft["sections"] = clean
    fixed = enforce_no_invention(draft, source_text)
    if fixed:
        notes.append(f"تم تعليم {fixed} رقم غير موجود في الصورة بـ {UNREADABLE} بعد فحص مخرجات الـ LLM.")
    return draft, notes


def enforce_no_invention(draft: dict, source_text: str) -> int:
    """Replace any number the model produced that is not in the OCR text."""
    allowed = _numbers(source_text)
    fixed = 0

    def scrub(text: str) -> str:
        nonlocal fixed

        def repl(m):
            nonlocal fixed
            tok = m.group(0)
            if tok in allowed:
                return tok
            fixed += 1
            return UNREADABLE

        return re.sub(r"\d+(?:[.,]\d+)*", repl, text or "")

    draft["title"] = scrub(draft.get("title", ""))
    draft["exec_summary"] = [scrub(x) for x in draft.get("exec_summary", [])]
    for s in draft.get("sections", []):
        s["heading"] = scrub(s.get("heading", ""))
        s["paragraphs"] = [scrub(x) for x in s.get("paragraphs", [])]
        s["bullets"] = [scrub(x) for x in s.get("bullets", [])]
        for t in s.get("tables", []):
            t["header"] = [scrub(c) for c in t.get("header", [])]
            t["rows"] = [[scrub(c) for c in row] for row in t.get("rows", [])]
    return fixed
