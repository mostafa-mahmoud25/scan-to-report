"""Ruled-table detection: find table boxes, then their row and column bands."""
from __future__ import annotations

import cv2
import numpy as np

from .preprocess import binarize


def _group(idx, gap=4):
    if len(idx) == 0:
        return []
    out, cur = [], [int(idx[0])]
    for i in idx[1:]:
        if i - cur[-1] <= gap:
            cur.append(int(i))
        else:
            out.append(int(np.mean(cur)))
            cur = [int(i)]
    out.append(int(np.mean(cur)))
    return out


def detect_tables(gray: np.ndarray, min_w_ratio=0.35, min_h=50):
    """Return list of dicts: {box:(x,y,w,h), rows:[y...], cols:[x...]} in page coords."""
    h, w = gray.shape[:2]
    ink = binarize(gray)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 30), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 40)))
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk, iterations=1)
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk, iterations=1)
    grid = cv2.add(hor, ver)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tables = []
    page_area = float(h * w)
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < min_w_ratio * w or bh < min_h:
            continue
        # a page frame or a full-page rule grid is not a table
        if bh > 0.75 * h or bw * bh > 0.6 * page_area:
            continue
        sub_h = hor[y:y + bh, x:x + bw]
        sub_v = ver[y:y + bh, x:x + bw]
        rows = _group(np.where(sub_h.sum(axis=1) > 0.55 * 255 * bw)[0])
        cols = _group(np.where(sub_v.sum(axis=0) > 0.55 * 255 * bh)[0])
        if len(rows) < 2:
            continue
        if not rows or rows[0] > 6:
            rows = [0] + rows
        if rows[-1] < bh - 6:
            rows = rows + [bh]
        band_h = [rows[i + 1] - rows[i] for i in range(len(rows) - 1)]
        if band_h and max(band_h) > 4 * (sorted(band_h)[len(band_h) // 2] or 1):
            continue  # uneven bands: a frame, not a table
        if len(rows) > 26:
            continue
        if len(cols) < 2:
            cols = [0, bw]
        elif cols[0] > 6:
            cols = [0] + cols
        if cols[-1] < bw - 6:
            cols = cols + [bw]
        tables.append({"box": (x, y, bw, bh), "rows": rows, "cols": cols})
    # merge nothing; return sorted top-to-bottom
    return sorted(tables, key=lambda t: t["box"][1])


def strip_rules(gray: np.ndarray) -> np.ndarray:
    """Erase table rules from a crop: long horizontal/vertical runs become white."""
    ink = binarize(gray)
    h, w = ink.shape[:2]
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 8), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 3)))
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk, iterations=1)
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk, iterations=1)
    rules = cv2.dilate(cv2.add(hor, ver), np.ones((3, 3), np.uint8), iterations=1)
    out = gray.copy()
    out[rules > 0] = 255
    return out


def _presence(gray, box, rows):
    x, y, w, h = box
    roi = gray[y:y + h, x:x + w]
    # rules are ink in every band; erase them or they look like content
    ink = binarize(strip_rules(roi))
    hh, ww = ink.shape[:2]
    presence = np.zeros(ww, dtype=np.int32)
    for ri in range(len(rows) - 1):
        band = ink[rows[ri] + 3: rows[ri + 1] - 3, :]
        if band.size == 0:
            continue
        presence += (band.sum(axis=0) > 0).astype(np.int32)
    return presence


def snap_columns(gray: np.ndarray, box, rows, cols, window_ratio=0.05):
    """Nudge rule-derived column boundaries onto real whitespace gaps.

    A rule that survives the photo can still sit a few pixels off, which pushes a
    word into the neighbouring cell. Snapping each boundary to the nearest
    ink-free run fixes that without changing the column count.
    """
    ww = box[2]
    if ww < 40 or len(cols) < 3:
        return cols
    presence = _presence(gray, box, rows)
    win = max(6, int(ww * window_ratio))
    out = [cols[0]]
    for k, b in enumerate(cols[1:-1], start=1):
        # never reach past the midpoint towards a neighbouring boundary, or two
        # boundaries can cross and the column between them loses its words
        reach = min(win, max(0, (b - out[-1]) // 2 - 1), max(0, (cols[k + 1] - b) // 2 - 1))
        if reach < 3:
            out.append(b)
            continue
        lo, hi = max(1, b - reach), min(ww - 1, b + reach)
        best, best_len, run, start = None, 0, 0, 0
        for i in range(lo, hi + 1):
            if presence[i] == 0:
                if run == 0:
                    start = i
                run += 1
                if run >= best_len:
                    best_len, best = run, (start + i) // 2
            else:
                run = 0
        out.append(best if (best is not None and best_len >= 3) else b)
    out.append(cols[-1])
    return out


def columns_from_ink(gray: np.ndarray, box, rows, min_gap_ratio=0.012):
    """Column separators = vertical whitespace that is empty in EVERY row band.

    Works whether or not the table has vertical rules, and does not depend on the
    rules surviving the photo: a gap counts only if no row puts ink in it.
    """
    x, y, w, h = box
    roi = gray[y:y + h, x:x + w]
    ink = binarize(strip_rules(roi))
    hh, ww = ink.shape[:2]
    if ww < 20 or hh < 10:
        return [0, ww]
    presence = np.zeros(ww, dtype=np.int32)
    for ri in range(len(rows) - 1):
        band = ink[rows[ri] + 3: rows[ri + 1] - 3, :]
        if band.size == 0:
            continue
        presence += (band.sum(axis=0) > 0).astype(np.int32)
    presence[:3] = 1
    presence[-3:] = 1
    empty = presence == 0
    min_gap = max(4, int(ww * min_gap_ratio))
    cols, run = [], 0
    for i, e in enumerate(empty):
        if e:
            run += 1
        else:
            if run >= min_gap:
                cols.append(int(i - run / 2))
            run = 0
    if run >= min_gap:
        cols.append(int(ww - run / 2))
    if not cols:
        return [0, ww]
    return [0] + [c for c in cols if 8 < c < ww - 8] + [ww]


def inside(box, outer, pad=4) -> bool:
    x, y, w, h = box
    ox, oy, ow, oh = outer
    cx, cy = x + w / 2.0, y + h / 2.0
    return (ox - pad) <= cx <= (ox + ow + pad) and (oy - pad) <= cy <= (oy + oh + pad)
