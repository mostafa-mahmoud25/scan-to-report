"""Run the whole pipeline from the command line:

    python -m backend.cli page.jpg -o out.pdf --template formal --appendix
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.pipeline import naming, pdf, preprocess, store  # noqa: E402
from backend.pipeline.ocr import get_provider  # noqa: E402
from backend.pipeline.structure import build_draft  # noqa: E402


def run(images, out_path="", template="formal", appendix=True, title="", date="", dump_json=""):
    provider = get_provider()
    pages, page_files = [], []
    for path in images:
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f"cannot read image: {path}")
        res = preprocess.process_page(bgr)
        ocr = provider.ocr_page(res["ocr_image"])
        d = ocr.to_dict()
        d["image"] = os.path.abspath(path)
        d["auto_corners"] = res["auto_detected"]
        pages.append(d)
        page_files.append(os.path.abspath(path))
        print(f"[ocr] {os.path.basename(path)}: blocks={len(d['blocks'])} tables={len(d['tables'])} conf={d['mean_conf']}")
    draft = build_draft(pages, {"title": title, "date": date})
    if dump_json:
        with open(dump_json, "w", encoding="utf-8") as f:
            json.dump(draft, f, ensure_ascii=False, indent=2)
    if not out_path:
        return draft
    data = pdf.render(draft, template, {"appendix": appendix})
    with open(out_path, "wb") as f:
        f.write(data)
    fname = naming.smart_filename(draft["title"], draft["date"], template)
    rid = store.save(draft, template, fname, os.path.abspath(out_path))
    print(f"[pdf] {out_path}  suggested name: {fname}  report id: {rid}")
    return draft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("-o", "--out", default="")
    ap.add_argument("--template", default="formal", choices=["formal", "field", "summary"])
    ap.add_argument("--no-appendix", action="store_true")
    ap.add_argument("--title", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--dump-json", default="")
    a = ap.parse_args()
    run(a.images, a.out, a.template, not a.no_appendix, a.title, a.date, a.dump_json)


if __name__ == "__main__":
    main()
