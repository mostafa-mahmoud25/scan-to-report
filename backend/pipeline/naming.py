"""Smart file naming: report title + date, filesystem safe."""
from __future__ import annotations

import re
import unicodedata

TEMPLATE_LABEL = {"formal": "تقرير-رسمي", "field": "تقرير-ميداني", "summary": "ملخص-منظم"}


def slugify(text: str, maxlen: int = 60) -> str:
    text = (text or "").strip()
    # drop the unreadable marker before punctuation stripping, so it cannot leak into the name
    text = text.replace("[غير واضح]", " ").replace("\u200e", "").replace("\u200f", "")
    text = re.sub(r"[\[\]{}<>\"'\\/:*?|#]+", " ", text)
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-.")
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    return text[:maxlen].strip("-.")


def smart_filename(title: str, date_iso: str, template: str = "formal", ext: str = "pdf") -> str:
    date = (date_iso or "").strip() or "undated"
    slug = slugify(title) or TEMPLATE_LABEL.get(template, "report")
    return f"{date}_{slug}.{ext}"
