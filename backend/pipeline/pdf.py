"""PDF rendering: Jinja2 HTML -> WeasyPrint.

WeasyPrint lays out through Pango/HarfBuzz, which is what makes the Arabic
correct: letters join, the bidi algorithm orders Arabic with embedded English,
numbers and technical symbols, and the text stays real text in the PDF, so it is
searchable and copyable.
"""
from __future__ import annotations

import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape

BACKEND = Path(__file__).resolve().parent.parent
TEMPLATES = BACKEND / "templates"
FONTS = BACKEND.parent / "assets" / "fonts"
TEMPLATE_NAMES = {
    "formal": "تقرير رسمي",
    "field": "تقرير ميداني",
    "summary": "ملخص منظم",
}


def _as_uri(path: str) -> str:
    """An <img src> must be a URL: spaces and non-ASCII in a path break it otherwise."""
    try:
        return Path(path).resolve().as_uri()
    except (ValueError, OSError):
        return ""


def _font_url(name: str) -> str:
    p = FONTS / name
    if not p.exists():
        return ""
    return p.resolve().as_uri()


AR_MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو",
             "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def _unread(text) -> Markup:
    """Escape the text, then make the unreadable marker visible."""
    s = str(escape("" if text is None else text))
    return Markup(s.replace("[غير واضح]", '<span class="unread">[غير واضح]</span>'))


def _is_num(text) -> bool:
    import re

    t = str(text or "").strip()
    return bool(t) and re.fullmatch(r"[\d\s.,%\u00b5\u00b0/\-+]+", t) is not None


def _ar_date(value) -> str:
    import re

    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(value or ""))
    if not m:
        return str(value or "")
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not 1 <= mo <= 12:
        return str(value)
    return f"{d} {AR_MONTHS[mo - 1]} {y}"


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES)),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["unread"] = _unread
    env.filters["is_num"] = _is_num
    env.filters["ar_date"] = _ar_date
    return env


def render(draft: dict, template: str = "formal", options: dict | None = None) -> bytes:
    from weasyprint import HTML

    options = dict(options or {})
    template = template if template in TEMPLATE_NAMES else "formal"
    fonts = {
        "naskh": _font_url("NotoNaskhArabic-Regular.ttf"),
        "naskh_bold": _font_url("NotoNaskhArabic-Bold.ttf"),
        "sans": _font_url("NotoSansArabic-Regular.ttf"),
        "sans_bold": _font_url("NotoSansArabic-Bold.ttf"),
        "latin": _font_url("NotoSans-Regular.ttf"),
        "latin_bold": _font_url("NotoSans-Bold.ttf"),
    }
    ctx = {
        "draft": draft,
        "template": template,
        "template_label": TEMPLATE_NAMES[template],
        "options": {
            "appendix": bool(options.get("appendix")),
            "page_numbers": options.get("page_numbers", True),
            "header_text": options.get("header_text", ""),
            "footer_text": options.get("footer_text", ""),
        },
        "fonts": fonts,
        "page_images": [_as_uri(x) for x in (draft.get("page_images") or []) if x],
        "has_cover": template == "formal",
    }
    html = _env().get_template(f"{template}.html").render(**ctx)
    base = TEMPLATES.resolve().as_uri() + "/"
    return HTML(string=html, base_url=base).write_pdf()


def render_to_file(draft: dict, out_path: str, template: str = "formal", options: dict | None = None) -> str:
    data = render(draft, template, options)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path
