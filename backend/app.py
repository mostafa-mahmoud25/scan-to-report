"""FastAPI app: the API the PWA talks to, plus the static front end.

Run:  uvicorn backend.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .pipeline import naming, pdf, preprocess, store
from .pipeline.ocr import get_provider
from .pipeline.structure import build_draft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
UPLOADS = os.path.join(DATA, "uploads")
REPORTS = os.path.join(DATA, "reports")
FRONTEND = os.path.join(ROOT, "frontend")
INDEX = os.path.join(DATA, "pages.json")
for d in (UPLOADS, REPORTS):
    os.makedirs(d, exist_ok=True)

app = FastAPI(title="Scan to Report", version="0.1.0")

# A free host publishes the app at a public URL. Setting APP_TOKEN puts a shared
# secret in front of every route, so only someone with the link can use it.
APP_TOKEN = os.environ.get("APP_TOKEN", "").strip()

UNLOCK_HTML = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Scan to Report</title>
<style>body{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;display:grid;place-items:center;height:100vh}
form{background:#fff;padding:24px;border-radius:16px;box-shadow:0 8px 24px rgba(16,24,40,.08);width:min(92vw,340px)}
h1{font-size:18px;margin:0 0 12px}input{width:100%;padding:12px;border:1px solid #e5e7eb;border-radius:11px;font-size:15px;box-sizing:border-box}
button{margin-top:10px;width:100%;padding:12px;border:0;border-radius:11px;background:#1d4ed8;color:#fff;font-size:15px;font-weight:700}</style>
</head><body><form onsubmit="location='/unlock?k='+encodeURIComponent(this.k.value);return false">
<h1>رمز الدخول</h1><input name="k" type="password" autofocus placeholder="access token"><button>دخول</button></form></body></html>"""


@app.middleware("http")
async def access_gate(request, call_next):
    if not APP_TOKEN:
        return await call_next(request)
    path = request.url.path
    if path == "/unlock" or path == "/api/health":
        return await call_next(request)
    if request.query_params.get("k") == APP_TOKEN:
        resp = await call_next(request)
        resp.set_cookie("scan_access", APP_TOKEN, max_age=31536000, httponly=True, samesite="lax", secure=True)
        return resp
    if request.cookies.get("scan_access") == APP_TOKEN:
        return await call_next(request)
    from fastapi.responses import HTMLResponse

    return HTMLResponse(UNLOCK_HTML, status_code=401)


@app.get("/unlock")
def unlock(k: str = ""):
    from fastapi.responses import HTMLResponse, RedirectResponse

    if k and k == APP_TOKEN:
        r = RedirectResponse("/", status_code=303)
        r.set_cookie("scan_access", APP_TOKEN, max_age=31536000, httponly=True, samesite="lax", secure=True)
        return r
    return HTMLResponse(UNLOCK_HTML, status_code=401)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def _load_index() -> dict:
    if os.path.exists(INDEX):
        try:
            with open(INDEX, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_index(idx: dict) -> None:
    with open(INDEX, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False)


PAGES = _load_index()

# One OCR at a time: tesseract is CPU-bound and a free host gives a fraction of a
# core, so parallel runs only make every page slower. Jobs let the browser poll
# instead of holding an HTTP request open for minutes.
OCR_LOCK = threading.Semaphore(1)
JOBS: dict = {}
JOBS_LOCK = threading.Lock()


def _page(pid: str) -> dict:
    if pid not in PAGES:
        raise HTTPException(404, "page not found")
    return PAGES[pid]


class CropIn(BaseModel):
    corners: Optional[List[List[float]]] = None
    shadow: bool = True
    contrast: bool = True


class DraftIn(BaseModel):
    pages: List[str]
    title: str = ""
    date: str = ""
    author: str = ""


class PdfIn(BaseModel):
    draft: dict
    template: str = "formal"
    options: dict = {}
    report_id: str = ""


MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024


@app.post("/api/pages")
async def add_page(file: UploadFile = File(...)):
    pid = uuid.uuid4().hex[:10]
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD // (1024 * 1024)} MB")
    arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "unsupported image")
    orig = os.path.join(UPLOADS, f"{pid}_original.jpg")
    cv2.imwrite(orig, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    res = preprocess.process_page(bgr)
    prev = os.path.join(UPLOADS, f"{pid}_preview.png")
    cv2.imwrite(prev, res["display_image"])
    ocr_img = os.path.join(UPLOADS, f"{pid}_ocr.png")
    cv2.imwrite(ocr_img, res["ocr_image"])
    PAGES[pid] = {
        "id": pid,
        "created_at": time.time(),
        "original": orig,
        "preview": prev,
        "ocr_image": ocr_img,
        "corners": res["corners"],
        "auto_detected": res["auto_detected"],
        "ocr": None,
    }
    _save_index(PAGES)
    return {
        "page_id": pid,
        "corners": res["corners"],
        "auto": res["auto_detected"],
        "original_url": f"/files/{os.path.basename(orig)}",
        "preview_url": f"/files/{os.path.basename(prev)}",
    }


@app.post("/api/pages/{pid}/crop")
def crop_page(pid: str, body: CropIn):
    p = _page(pid)
    bgr = cv2.imread(p["original"])
    res = preprocess.process_page(bgr, quad=body.corners, do_shadow=body.shadow, do_contrast=body.contrast)
    cv2.imwrite(p["preview"], res["display_image"])
    cv2.imwrite(p["ocr_image"], res["ocr_image"])
    p["corners"] = res["corners"]
    p["ocr"] = None  # content changed, re-read it
    _save_index(PAGES)
    return {"preview_url": f"/files/{os.path.basename(p['preview'])}?t={int(time.time())}", "corners": res["corners"]}


def _run_ocr(job_id: str, pid: str) -> None:
    with OCR_LOCK:
        started = time.time()
        with JOBS_LOCK:
            JOBS[job_id].update(state="running", started=started)
        try:
            p = PAGES.get(pid)
            if not p:
                raise RuntimeError("page disappeared (the instance restarted)")
            provider = get_provider()
            img = cv2.imread(p["ocr_image"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise RuntimeError("page image is unreadable")
            result = provider.ocr_page(img)
            p["ocr"] = result.to_dict()
            _save_index(PAGES)
            with JOBS_LOCK:
                JOBS[job_id].update(state="done", result=p["ocr"], ended=time.time())
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id].update(state="error", error=str(exc), ended=time.time())


@app.post("/api/pages/{pid}/ocr")
def ocr_page(pid: str):
    """Start (or join) the read job for a page. Returns a job id to poll."""
    p = _page(pid)
    if p.get("ocr"):
        return {"state": "done", "result": p["ocr"], "cached": True}
    jid = p.get("job")
    with JOBS_LOCK:
        if jid and jid in JOBS and JOBS[jid]["state"] in ("queued", "running"):
            return {"job_id": jid, "state": JOBS[jid]["state"], "cached": False}
        jid = uuid.uuid4().hex[:12]
        JOBS[jid] = {"state": "queued", "page_id": pid, "created": time.time()}
        p["job"] = jid
        _save_index(PAGES)
    threading.Thread(target=_run_ocr, args=(jid, pid), daemon=True).start()
    return {"job_id": jid, "state": "queued", "cached": False}


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job:
            raise HTTPException(404, "job not found (the instance may have restarted; read the page again)")
        out = {k: v for k, v in job.items() if k != "result"}
        if job["state"] == "done":
            out["result"] = job["result"]
        if job.get("started"):
            out["elapsed"] = round((job.get("ended") or time.time()) - job["started"], 1)
    return out


@app.post("/api/reports/draft")
def make_draft(body: DraftIn):
    pages = []
    for pid in body.pages:
        p = _page(pid)
        if not p.get("ocr"):
            raise HTTPException(409, f"page {pid} has not been read yet")
        d = dict(p["ocr"])
        d["image"] = p["original"]
        pages.append(d)
    draft = build_draft(pages, {"title": body.title, "date": body.date, "author": body.author})
    draft["page_ids"] = body.pages
    return draft


@app.post("/api/reports/pdf")
def make_pdf(body: PdfIn):
    draft = body.draft
    fname = naming.smart_filename(draft.get("title", ""), draft.get("date", ""), body.template)
    rid = body.report_id or uuid.uuid4().hex[:12]
    path = os.path.join(REPORTS, f"{rid}.pdf")
    data = pdf.render(draft, body.template, body.options)
    with open(path, "wb") as f:
        f.write(data)
    if body.report_id and store.get(body.report_id):
        store.update(body.report_id, draft, body.template, fname, path)
    else:
        store.save(draft, body.template, fname, path, rid=rid)
    return {"report_id": rid, "filename": fname, "url": f"/files/{rid}.pdf", "bytes": len(data)}


@app.get("/api/reports")
def list_reports():
    return {"reports": store.list_reports()}


@app.get("/api/reports/{rid}")
def get_report(rid: str):
    r = store.get(rid)
    if not r:
        raise HTTPException(404, "report not found")
    return r


@app.delete("/api/reports/{rid}")
def delete_report(rid: str):
    ok = store.delete(rid)
    if not ok:
        raise HTTPException(404, "report not found")
    return {"deleted": True}


@app.get("/api/health")
def health():
    provider = get_provider()
    return {
        "ok": True,
        "ocr_provider": provider.name,
        "tessdata": getattr(provider, "tessdata", ""),
        "languages": getattr(provider, "langs", ""),
        "llm_structuring": bool(os.environ.get("LLM_API_KEY")),
    }


@app.get("/files/{name}")
def get_file(name: str):
    safe = os.path.basename(name)
    if safe != name or not safe:
        raise HTTPException(404, "not found")
    for folder in (UPLOADS, REPORTS):
        path = os.path.realpath(os.path.join(folder, safe))
        root = os.path.realpath(folder)
        if os.path.commonpath([root, path]) != root:
            continue
        if os.path.isfile(path):
            return FileResponse(path)
    raise HTTPException(404, "not found")


if os.path.isdir(FRONTEND):
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="app")
