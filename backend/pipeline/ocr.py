"""OCR layer.

Two interchangeable providers behind one interface:

* ``tesseract`` - offline, free, no key. Word confidences come from Tesseract, so
  a low-confidence word is replaced by the [غير واضح] marker instead of being
  guessed. Ruled tables are reconstructed cell by cell.
* ``vision-llm`` - optional, needs an API key (OpenAI-compatible or Gemini).
  The page image goes to a multimodal model that returns blocks + tables as JSON,
  with the same rule: anything it cannot read must come back as [غير واضح].

Nothing in this module invents text: a token that cannot be read is marked.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import cv2
import numpy as np

from .table import columns_from_ink, detect_tables, inside, snap_columns, strip_rules

UNREADABLE = "[غير واضح]"
CONF_OK = float(os.environ.get("OCR_CONF_MIN", "62"))
CONF_NUMBER = float(os.environ.get("OCR_CONF_NUMBER", "80"))
LANGS = os.environ.get("OCR_LANGS", "ara+eng")
# a smaller canvas is much cheaper on a slow host; 2000 px suits a laptop, 1400 a free tier
MAX_OCR_SIDE = int(os.environ.get("OCR_MAX_SIDE", "2000"))
TESSDATA = os.environ.get("TESSDATA_DIR", "")

# tesseract leaks bidi control marks into tokens; they must not reach the PDF
BIDI_MARKS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


@dataclass
class Word:
    text: str
    conf: float
    box: tuple


@dataclass
class Block:
    kind: str          # heading | paragraph | bullet | note
    text: str
    conf: float
    box: tuple


@dataclass
class TableData:
    rows: List[List[str]]
    header: List[str]
    box: tuple
    conf: float
    unreadable_cells: int = 0


@dataclass
class PageOCR:
    blocks: List[Block] = field(default_factory=list)
    tables: List[TableData] = field(default_factory=list)
    mean_conf: float = 0.0
    provider: str = "tesseract"
    languages: str = LANGS

    def to_dict(self):
        return {
            "blocks": [asdict(b) for b in self.blocks],
            "tables": [asdict(t) for t in self.tables],
            "mean_conf": round(self.mean_conf, 1),
            "provider": self.provider,
            "languages": self.languages,
        }

    def flat_text(self) -> str:
        out = []
        for item in sorted(
            [("b", b) for b in self.blocks] + [("t", t) for t in self.tables],
            key=lambda x: x[1].box[1],
        ):
            kind, obj = item
            if kind == "b":
                out.append(obj.text)
            else:
                for r in ([obj.header] if obj.header else []) + obj.rows:
                    out.append(" | ".join(r))
        return "\n".join(out)


def _is_numberish(tok: str) -> bool:
    t = tok.translate(_AR_DIGITS)
    return bool(re.search(r"\d", t))


def _clean(tok: str) -> str:
    tok = tok.strip()
    for _ in range(4):
        tok = tok.strip().strip("|").strip().strip(BIDI_MARKS).strip()
    return tok


class TesseractProvider:
    name = "tesseract"

    def __init__(self, langs: str = LANGS, tessdata: str = TESSDATA):
        import pytesseract  # imported lazily so the module loads without it

        self.pt = pytesseract
        self.langs = langs
        self.tessdata = tessdata or self._find_tessdata()
        self._base = f"--tessdata-dir {self.tessdata}" if self.tessdata else ""
        self.available = shutil.which("tesseract") is not None
        self.has_eng = True
        # drop languages whose model file is missing instead of failing the whole read
        if self.tessdata and os.path.isdir(self.tessdata):
            have = {
                f[: -len(".traineddata")]
                for f in os.listdir(self.tessdata)
                if f.endswith(".traineddata")
            }
            wanted = [x for x in self.langs.split("+") if x]
            kept = [x for x in wanted if x in have]
            self.has_eng = "eng" in have
            if kept and kept != wanted:
                self.langs = "+".join(kept)
                self.missing_langs = [x for x in wanted if x not in have]
            elif not kept:
                raise RuntimeError(
                    f"no OCR model found in {self.tessdata} (need ara/eng); run scripts/get_tessdata.sh"
                )

    @staticmethod
    def _find_tessdata() -> str:
        for cand in (
            os.path.join(os.path.dirname(__file__), "..", "..", "assets", "tessdata"),
            "/usr/share/tesseract-ocr/5/tessdata",
            "/usr/share/tesseract-ocr/4.00/tessdata",
            "/usr/share/tessdata",
        ):
            if os.path.isdir(cand) and any(f.endswith(".traineddata") for f in os.listdir(cand)):
                return os.path.abspath(cand)
        return ""

    def _data(self, img: np.ndarray, psm: int = 3, lang: Optional[str] = None):
        self.calls = getattr(self, "calls", 0) + 1
        cfg = f"{self._base} --psm {psm} --dpi 300 -c preserve_interword_spaces=1".strip()
        return self.pt.image_to_data(
            img, lang=lang or self.langs, config=cfg, output_type=self.pt.Output.DICT
        )

    def words(self, img: np.ndarray, psm: int = 6, lang: Optional[str] = None) -> List[Word]:
        d = self._data(img, psm=psm, lang=lang)
        out = []
        for i, txt in enumerate(d["text"]):
            if not _clean(txt):
                continue
            try:
                conf = float(d["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            out.append(
                Word(_clean(txt), conf, (d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
            )
        return out

    # ---- tables -----------------------------------------------------------
    def _ocr_table(self, gray: np.ndarray, t: dict) -> TableData:
        x, y, bw, bh = t["box"]
        roi = gray[y:y + bh, x:x + bw]
        rows = t["rows"]
        cols = t["cols"] if len(t["cols"]) >= 3 else columns_from_ink(gray, t["box"], rows)
        cols = snap_columns(gray, t["box"], rows, cols, window_ratio=0.03)
        if len(rows) < 2 or len(cols) < 2:
            return TableData([], [], (x, y, bw, bh), 0.0, 0)

        # One OCR pass for the whole grid: a per-row pass costs one model load per
        # row, which dominates the page time on a slow CPU.
        # Grid lines read as garbage by a whole-table pass: whiten them first.
        flat = roi.copy()
        for r in rows:
            cv2.line(flat, (0, r), (flat.shape[1], r), 255, 3)
        for c in cols:
            cv2.line(flat, (c, 0), (c, flat.shape[0]), 255, 3)
        pad_x, pad_y = 8, 12
        crop = cv2.copyMakeBorder(flat, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
        base_w = crop.shape[1]
        target_h = max(60, 26 * max(1, len(rows) - 1))
        crop = _upscale(crop, target_h, max_scale=4.0)
        scale = crop.shape[1] / float(base_w)
        words = self.words(crop, psm=6)
        if self.has_eng and any(
            re.search(r"[A-Za-z]", w.text or "") and w.conf < CONF_OK for w in words
        ):
            words = merge_latin(words, self.words(crop, psm=6, lang="eng"))

        grid = [["" for _ in range(len(cols) - 1)] for _ in range(len(rows) - 1)]
        confs: List[float] = []
        for w in words:
            if not any(ch.isalnum() for ch in (w.text or "")):
                continue
            cx = (w.box[0] + w.box[2] / 2.0) / scale - pad_x
            cy = (w.box[1] + w.box[3] / 2.0) / scale - pad_y
            ri = _band_of(cy, rows)
            ci = _column_of(cx, cols)
            if ri is None or ci is None:
                continue
            text = w.text
            if _is_numberish(text) and w.conf < CONF_NUMBER:
                text = UNREADABLE
            elif w.conf < CONF_OK:
                text = UNREADABLE
            grid[ri][ci] = (grid[ri][ci] + " " + text).strip() if grid[ri][ci] else text
            confs.append(max(w.conf, 0))

        # Rescue cells that have ink but no reading. All rescue crops go into one
        # tall sheet and are read in a single pass: one model load instead of one
        # per cell, which is what made a page take minutes on a slow CPU.
        jobs = []
        for ri in range(len(grid)):
            for ci in range(len(grid[ri])):
                cell = grid[ri][ci]
                if cell and UNREADABLE not in cell:
                    continue
                if len(jobs) >= 8:
                    break
                crop_cell = roi[rows[ri] + 3: rows[ri + 1] - 3, cols[ci] + 4: cols[ci + 1] - 4]
                if crop_cell.size == 0 or min(crop_cell.shape[:2]) < 8:
                    continue
                if float((crop_cell < 200).mean()) < 0.004:
                    continue  # blank cell: no ink, nothing to read
                c2 = cv2.copyMakeBorder(crop_cell, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
                jobs.append((ri, ci, _upscale(c2, 110, max_scale=4.0)))

        if jobs:
            gap = 30
            sheet_w = max(j[2].shape[1] for j in jobs) + 8
            sheet_h = sum(j[2].shape[0] for j in jobs) + gap * (len(jobs) + 1)
            sheet = np.full((sheet_h, sheet_w), 255, np.uint8)
            spans = []
            ytop = gap
            for ri, ci, im in jobs:
                sheet[ytop:ytop + im.shape[0], 4:4 + im.shape[1]] = im
                spans.append((ri, ci, ytop, ytop + im.shape[0]))
                ytop += im.shape[0] + gap
            ws = self.words(sheet, psm=6)
            if self.has_eng and any(
                re.search(r"[A-Za-z]", w.text or "") and w.conf < CONF_OK for w in ws
            ):
                ws = merge_latin(ws, self.words(sheet, psm=6, lang="eng"))
            grouped = {i: [] for i in range(len(jobs))}
            for w in ws:
                cy = w.box[1] + w.box[3] / 2.0
                for i, (_, _, y0, y1) in enumerate(spans):
                    if y0 - gap / 2 <= cy <= y1 + gap / 2:
                        grouped[i].append(w)
                        break
            for i, (ri, ci, _, _) in enumerate(spans):
                cell_words = [w for w in grouped[i] if any(ch.isalnum() for ch in (w.text or ""))]
                if not cell_words:
                    continue
                conf = float(np.mean([max(w.conf, 0) for w in cell_words]))
                if conf < CONF_OK:
                    continue
                grid[ri][ci] = " ".join(
                    UNREADABLE if (_is_numberish(w.text) and w.conf < CONF_NUMBER) or w.conf < CONF_OK else w.text
                    for w in cell_words
                )
                confs.append(conf)

        unreadable = sum(1 for row in grid for c in row if UNREADABLE in c or not c)

        if not grid:
            return TableData([], [], (x, y, bw, bh), 0.0, 0)
        if _is_rtl(grid):
            grid = [list(reversed(row)) for row in grid]
        header = grid[0] if len(grid) > 1 else []
        body = grid[1:] if len(grid) > 1 else grid
        return TableData(rows=body, header=header, box=(x, y, bw, bh),
                         conf=float(np.mean(confs)) if confs else 0.0,
                         unreadable_cells=unreadable)

    # ---- page -------------------------------------------------------------
    def ocr_page(self, gray: np.ndarray) -> PageOCR:
        if not self.available:
            raise RuntimeError("tesseract binary not found; install tesseract or set OCR_PROVIDER")
        gray = _upscale(gray, MAX_OCR_SIDE, max_scale=2.5)
        tables_raw = detect_tables(gray)
        tables = [self._ocr_table(gray, t) for t in tables_raw]

        masked = gray.copy()
        for t in tables_raw:
            x, y, w, h = t["box"]
            masked[max(0, y - 3): y + h + 3, max(0, x - 3): x + w + 3] = 255

        blocks = self._blocks(masked, [t["box"] for t in tables_raw])
        confs = [b.conf for b in blocks if b.conf > 0] + [t.conf for t in tables if t.conf > 0]
        return PageOCR(
            blocks=blocks,
            tables=tables,
            mean_conf=float(np.mean(confs)) if confs else 0.0,
            provider=self.name,
            languages=self.langs,
        )

    def _blocks(self, gray: np.ndarray, table_boxes) -> List[Block]:
        d = self._data(gray, psm=3)
        latin = []  # English model runs below, only over lines that need it
        lines = {}
        for i, txt in enumerate(d["text"]):
            if not _clean(txt):
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            try:
                conf = float(d["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            lines.setdefault(key, []).append(
                Word(_clean(txt), conf, (d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
            )
        if self.has_eng:
            need = [w for ws in lines.values() for w in ws
                    if re.search(r"[A-Za-z]", w.text or "") and w.conf < CONF_OK]
            if need:
                y0 = max(0, min(w.box[1] for w in need) - 12)
                y1 = min(gray.shape[0], max(w.box[1] + w.box[3] for w in need) + 12)
                band = gray[y0:y1, :]
                if band.size and band.shape[0] > 10:
                    for w in self.words(band, psm=6, lang="eng"):
                        latin.append(Word(w.text, w.conf, (w.box[0], w.box[1] + y0, w.box[2], w.box[3])))

        rows = []
        for key, words in lines.items():
            words = merge_latin(words, latin)
            text = " ".join(
                UNREADABLE
                if (w.conf < CONF_OK or (_is_numberish(w.text) and w.conf < CONF_NUMBER))
                else w.text
                for w in words
            )
            x0 = min(w.box[0] for w in words)
            y0 = min(w.box[1] for w in words)
            x1 = max(w.box[0] + w.box[2] for w in words)
            y1 = max(w.box[1] + w.box[3] for w in words)
            confs = [max(w.conf, 0) for w in words]
            rows.append(
                {"text": text, "box": (x0, y0, x1 - x0, y1 - y0), "conf": float(np.mean(confs))}
            )
        rows.sort(key=lambda r: (r["box"][1], r["box"][0]))
        rows = [r for r in rows if not any(inside(r["box"], tb) for tb in table_boxes)]
        if not rows:
            return []

        heights = sorted(r["box"][3] for r in rows)
        med_h = heights[len(heights) // 2] or 1

        blocks: List[Block] = []
        for r in rows:
            text = r["text"]
            kind = "paragraph"
            if re.match(r"^\s*([-•*–—]|\(?\d+[\.\)]|[\u0660-\u0669]+[\.\)])\s+", text):
                kind = "bullet"
                text = re.sub(r"^\s*([-•*–—]|\(?[\d\u0660-\u0669]+[\.\)])\s+", "", text)
            elif (
                r["box"][3] > med_h * 1.32
                or (len(text) < 60 and text.rstrip().endswith(":"))
                or (
                    len(text) <= 42
                    and len(text.split()) <= 5
                    and not re.search(r"[.،,؛;:]$", text)
                    and not _is_numberish(text)
                    and text[:1] not in "0123456789"
                )
            ):
                kind = "heading"
            # merge a wrapped line into the previous paragraph
            if kind == "paragraph" and blocks and blocks[-1].kind in ("paragraph", "bullet"):
                prev = blocks[-1]
                gap = r["box"][1] - (prev.box[1] + prev.box[3])
                if gap < med_h * 0.9:
                    prev.text = f"{prev.text} {text}"
                    px, py, pw, ph = prev.box
                    nx, ny, nw, nh = r["box"]
                    right = max(px + pw, nx + nw)
                    bottom = max(py + ph, ny + nh)
                    prev.box = (min(px, nx), min(py, ny), right - min(px, nx), bottom - min(py, ny))
                    prev.conf = min(prev.conf, r["conf"])
                    continue
            blocks.append(Block(kind, text, r["conf"], r["box"]))
        return blocks


def _is_rtl(grid) -> bool:
    # the unreadable marker is Arabic text; counting it would let a Latin table with
    # many blank/unreadable cells flip to right-to-left
    text = " ".join(c for row in grid for c in row).replace(UNREADABLE, " ")
    ar = len(re.findall(r"[\u0621-\u064A]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return ar > 0 and ar >= la


def _band_of(cy: float, rows: List[int]):
    for i in range(len(rows) - 1):
        if rows[i] - 2 <= cy <= rows[i + 1] + 2:
            return i
    return None


def _column_of(cx: float, cols: List[int]):
    for i in range(len(cols) - 1):
        if cols[i] - 2 <= cx <= cols[i + 1] + 2:
            return i
    return None


def _overlap(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / float(min(aw * ah, bw * bh) or 1)


def merge_latin(primary: List[Word], latin: List[Word], slack: float = 12.0) -> List[Word]:
    """Keep the Arabic-model reading unless the Latin pass read an ASCII token better.

    Tesseract's Arabic model systematically under-scores Latin/digit tokens, so a
    second English pass is merged in per word instead of lowering the threshold.
    """
    out = []
    used = set()
    for w in primary:
        asciiish = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-\.,/#%µ+]*", w.text or "") is not None
        if not asciiish:
            # an Arabic word is never replaced by an English-model reading of it
            out.append(w)
            continue
        best, best_conf = None, w.conf
        for j, lw in enumerate(latin):
            if j in used:
                continue
            if not re.search(r"[A-Za-z0-9]", lw.text or ""):
                continue
            if _overlap(w.box, lw.box) > 0.4 or (
                abs(lw.box[1] - w.box[1]) < slack and abs(lw.box[0] - w.box[0]) < slack * 2
            ):
                if lw.conf > best_conf + 5:
                    best, best_conf = j, lw.conf
        if best is not None:
            used.add(best)
            out.append(latin[best])
        else:
            out.append(w)
    # The Arabic model can drop a Latin/digit token entirely. Add the English reading
    # of such a word, but only inside this line's own band: the English pass covers the
    # whole page, and appending every unmatched token would drag other lines in.
    if out:
        lx0 = min(w.box[0] for w in out)
        ly0 = min(w.box[1] for w in out)
        lx1 = max(w.box[0] + w.box[2] for w in out)
        ly1 = max(w.box[1] + w.box[3] for w in out)
        band_h = max(8, ly1 - ly0)
        for j, lw in enumerate(latin):
            if j in used or lw.conf < max(CONF_OK, 70):
                continue
            if not re.search(r"[A-Za-z0-9]", lw.text or ""):
                continue
            cy = lw.box[1] + lw.box[3] / 2.0
            cx = lw.box[0] + lw.box[2] / 2.0
            if not (ly0 - band_h * 0.4 <= cy <= ly1 + band_h * 0.4):
                continue
            if not (lx0 - band_h <= cx <= lx1 + band_h):
                continue
            if any(_overlap(lw.box, w.box) > 0.2 for w in out):
                continue
            out.append(lw)
    # keep reading order: Tesseract returns RTL lines right-to-left, so sort by x
    # descending for an Arabic-dominant line and ascending for a Latin one
    arabic = sum(1 for w in out if re.search(r"[\u0621-\u064A]", w.text or ""))
    latin_count = len(out) - arabic
    return sorted(out, key=(lambda w: -w.box[0]) if arabic >= latin_count else (lambda w: w.box[0]))


def _upscale(img: np.ndarray, target_h: float, max_scale: float = 3.0) -> np.ndarray:
    h = img.shape[0]
    if h >= target_h:
        return img
    s = min(max_scale, target_h / max(h, 1))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------
# Optional cloud provider: one multimodal call returns blocks + tables.
# --------------------------------------------------------------------------
VISION_PROMPT = """You extract text from a scanned page. Return STRICT JSON:
{"blocks":[{"kind":"heading|paragraph|bullet","text":"..."}],
 "tables":[{"header":["..."],"rows":[["..."]]}]}
Rules:
- Transcribe exactly what is on the page. Never add, complete, translate or summarize.
- Keep every number exactly as printed.
- If a word, number or cell cannot be read with confidence, write [غير واضح] in its place.
- Keep Arabic as Arabic and English as English. Do not reorder words.
- No commentary outside the JSON."""


class VisionLLMProvider:
    """Needs an API key. Works with any OpenAI-compatible vision endpoint or Gemini."""

    name = "vision-llm"

    def __init__(self):
        self.base_url = os.environ.get("VISION_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("VISION_MODEL", "gpt-4o-mini")
        self.key = os.environ.get("VISION_API_KEY", "")
        if not self.key:
            raise RuntimeError("VISION_API_KEY is not set")

    def ocr_page(self, gray: np.ndarray) -> PageOCR:
        import urllib.request

        ok, buf = cv2.imencode(".png", gray)
        if not ok:
            raise RuntimeError("could not encode the page image for the vision provider")
        b64 = base64.b64encode(buf.tobytes()).decode()
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "temperature": 0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            body = json.loads(r.read().decode())
        raw = body["choices"][0]["message"]["content"]
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M))
        blocks = [
            Block(b.get("kind", "paragraph"), b.get("text", ""), 0.0, (0, i * 20, 0, 18))
            for i, b in enumerate(data.get("blocks", []))
        ]
        tables = [
            TableData(
                rows=t.get("rows", []),
                header=t.get("header", []),
                box=(0, 0, 0, 0),
                conf=0.0,
            )
            for t in data.get("tables", [])
        ]
        # no measured confidence: 0 keeps the number honest and flags it for review
        return PageOCR(blocks=blocks, tables=tables, mean_conf=0.0, provider=self.name)


def get_provider():
    which = os.environ.get("OCR_PROVIDER", "tesseract").lower()
    if which in ("vision-llm", "openai", "gemini"):
        return VisionLLMProvider()
    return TesseractProvider()
