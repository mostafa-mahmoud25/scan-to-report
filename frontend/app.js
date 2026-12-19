// Scan to Report — PWA front end. No build step, no framework.
const $ = (s) => document.querySelector(s);
const state = {
  pages: [],          // {id, original_url, preview_url, ocr, mean_conf}
  draft: null,
  template: "formal",
  reportId: "",
  stream: null,
  showOriginal: false,
};

const TEMPLATES = [
  { id: "formal", name: "تقرير رسمي", note: "غلاف + ملخص تنفيذي + أقسام مرقّمة" },
  { id: "field", name: "تقرير ميداني", note: "رأس بيانات وصور الصفحة داخل التقرير" },
  { id: "summary", name: "ملخص منظم", note: "صفحة واحدة مضغوطة بنقاط في عمودين" },
];

/* ---------------- utilities ---------------- */
function toast(msg, ms = 2600) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function markUnread(text) {
  return esc(text).replaceAll("[غير واضح]", '<span class="unread">[غير واضح]</span>');
}
// Anything the server or the network says becomes a plain Arabic message; a raw
// English detail must never reach the user.
function explain(status, detail) {
  const d = (detail || "").toLowerCase();
  if (d.includes("page not found")) return { code: "gone", msg: "الصفحة راحت من السيرفر — برفعها تاني." };
  if (d.includes("job not found")) return { code: "gone", msg: "الخدمة صحّت من جديد — بكمل القراءة." };
  if (d.includes("not been read")) return { code: "unread", msg: "الصفحة محتاجة تتقرأ تاني." };
  if (status === 401) return { code: "auth", msg: "الجلسة انتهت — افتح لينك الدخول تاني." };
  if (status === 413) return { code: "big", msg: "الصورة كبيرة أوي — صوّرها بجودة أقل." };
  if (status === 400) return { code: "bad", msg: "الملف مش صورة مقروءة." };
  return { code: "err", msg: "حصل خطأ مؤقت، جرّب تاني." };
}

const TRANSIENT = new Set([502, 503, 504]);

// A free instance sleeps and takes ~50s to wake. A request that lands while it
// starts gets 502/503 or a network error: wait and retry instead of failing.
async function api(path, opts = {}, cfg = {}) {
  const deadline = Date.now() + (cfg.timeoutMs || 180000);
  let wait = 1500;
  let told = false;
  for (;;) {
    let res;
    try {
      res = await fetch(path, opts);
    } catch (e) {
      if (Date.now() >= deadline) {
        const err = new Error("مفيش اتصال بالخدمة — اتأكد من النت وجرّب تاني");
        err.code = "net";
        throw err;
      }
      if (!told) { toast("الخدمة صحّت من جديد، بكمل", 4000); told = true; }
      await new Promise((r) => setTimeout(r, wait));
      wait = Math.min(wait * 1.6, 8000);
      continue;
    }
    if (res.ok) return res.json();
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    if (TRANSIENT.has(res.status) && Date.now() < deadline) {
      if (!told) { toast("الخدمة صحّت من جديد، بكمل", 4000); told = true; }
      await new Promise((r) => setTimeout(r, wait));
      wait = Math.min(wait * 1.6, 8000);
      continue;
    }
    const e = explain(res.status, detail);
    const err = new Error(e.msg);
    err.code = e.code;
    err.status = res.status;
    throw err;
  }
}
function show(screen) {
  document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
  $(`#screen-${screen}`).classList.add("active");
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.screen === screen));
  if (screen === "history") loadHistory();
}

/* ---------------- theme ---------------- */
const savedTheme = localStorage.getItem("theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#theme").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
};

document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => show(t.dataset.screen)));

/* ---------------- camera ---------------- */
$("#btn-camera").onclick = async () => {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 } },
      audio: false,
    });
    $("#video").srcObject = state.stream;
    await $("#video").play();
    $(".viewport").classList.add("live");
    $("#btn-camera").hidden = true;
    $("#btn-shot").hidden = false;
  } catch (err) {
    toast("تعذر فتح الكاميرا: " + err.message + " — استخدم رفع صور.");
  }
};

$("#btn-shot").onclick = async () => {
  const v = $("#video");
  if (!v.videoWidth || !v.videoHeight) {
    toast("الكاميرا لسه بتفتح — استنى ثانية وجرب تاني.");
    return;
  }
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
  await uploadFiles([new File([blob], "capture.jpg", { type: "image/jpeg" })]);
};

$("#file").onchange = (e) => uploadFiles([...e.target.files]);
$("#btn-clear").onclick = () => {
  state.pages = [];
  state.draft = null;
  renderPages();
};

async function uploadFiles(files) {
  const images = files.filter((f) => f.type.startsWith("image/"));
  if (!images.length) { toast("الملفات دي مش صور."); return; }
  let added = 0;
  for (const f of images) {
    const fd = new FormData();
    fd.append("file", f);
    try {
      const p = await api("/api/pages", { method: "POST", body: fd });
      state.pages.push({ ...p, id: p.page_id || p.id, file: f, mean_conf: null });
      added += 1;
      renderPages();
    } catch (err) {
      toast("تعذر رفع صورة: " + err.message, 4000);
    }
  }
  toast(added === images.length
    ? "تمت إضافة " + added + " صفحة"
    : "تمت إضافة " + added + " من " + images.length);
}

function renderPages() {
  const ol = $("#pages");
  ol.innerHTML = "";
  $("#page-count").textContent = state.pages.length;
  $("#pages-empty").hidden = state.pages.length > 0;
  $("#btn-read").disabled = state.pages.length === 0;
  state.pages.forEach((p, i) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <img src="${p.preview_url}" alt="صفحة ${i + 1}">
      <div class="meta">
        <b>صفحة ${i + 1}</b>
        <span>${p.auto ? "تم اكتشاف حدود الورقة تلقائيًا" : "لم يتم اكتشاف الحدود — استخدم الصورة كاملة"}</span>
      </div>
      <button class="icon-btn" data-act="up" ${i === 0 ? "disabled" : ""} title="لأعلى">▲</button>
      <button class="icon-btn" data-act="down" ${i === state.pages.length - 1 ? "disabled" : ""} title="لأسفل">▼</button>
      <button class="icon-btn" data-act="del" title="حذف">✕</button>`;
    li.querySelectorAll("[data-act]").forEach((b) => {
      b.onclick = () => {
        const act = b.dataset.act;
        if (act === "del") state.pages.splice(i, 1);
        if (act === "up" && i > 0) [state.pages[i - 1], state.pages[i]] = [state.pages[i], state.pages[i - 1]];
        if (act === "down" && i < state.pages.length - 1) [state.pages[i + 1], state.pages[i]] = [state.pages[i], state.pages[i + 1]];
        renderPages();
      };
    });
    ol.appendChild(li);
  });
}

/* ---------------- read + draft ---------------- */
// The page record lives on the instance's ephemeral disk. After a sleep or a
// restart it is gone, so the browser puts the same image back and carries on.
async function pageOrRecover(p) {
  if (p.id) return p;
  if (!p.file) throw Object.assign(new Error("الصورة مش متاحة — ارفعها تاني."), { code: "gone" });
  const fd = new FormData();
  fd.append("file", p.file);
  const fresh = await api("/api/pages", { method: "POST", body: fd });
  p.id = fresh.page_id || fresh.id;
  p.corners = fresh.corners;
  p.auto = fresh.auto;
  p.preview_url = fresh.preview_url;
  p.ocr = null;
  return p;
}

$("#btn-read").onclick = async () => {
  const btn = $("#btn-read");
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span> جاري قراءة الصفحات...';
  try {
    for (let i = 0; i < state.pages.length; i++) {
      const p = state.pages[i];
      const label = state.pages.length > 1 ? ` (صفحة ${i + 1} من ${state.pages.length})` : "";
      btn.innerHTML = `<span class="spin"></span> جاري قراءة الصفحة${label}...`;
      const started = Date.now();
      let ocr = null;
      for (let attempt = 0; attempt < 3 && !ocr; attempt++) {
        await pageOrRecover(p);
        let kick;
        try {
          kick = await api(`/api/pages/${p.id}/ocr`, { method: "POST" });
        } catch (err) {
          if (err.code === "gone" && attempt < 2) { p.id = null; continue; }
          throw err;
        }
        ocr = kick.result;
        if (ocr) break;
        const jid = kick.job_id;
        for (;;) {
          await new Promise((r) => setTimeout(r, 3000));
          let st;
          try {
            st = await api(`/api/jobs/${jid}`);
          } catch (err) {
            if (err.code === "gone" && attempt < 2) { p.id = null; break; }
            throw err;
          }
          const secs = Math.round((Date.now() - started) / 1000);
          btn.innerHTML = `<span class="spin"></span> جاري القراءة${label} — ${secs} ثانية`;
          if (st.state === "done") { ocr = st.result; break; }
          if (st.state === "error") throw new Error(st.error || "فشلت القراءة، جرّب تاني.");
          if (secs > 900) throw new Error("القراءة طالت أكتر من 15 دقيقة — جرّب صفحة واحدة.");
        }
      }
      if (!ocr) throw new Error("تعذر قراءة الصفحة، جرّب تاني.");
      p.ocr = ocr;
      p.mean_conf = ocr.mean_conf;
    }
    const draft = await api("/api/reports/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pages: state.pages.map((p) => p.id), title: "", date: "" }),
    });
    state.draft = draft;
    fillDraftForm();
    renderDraft();
    show("review");
  } catch (err) {
    toast("فشلت القراءة: " + err.message, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = "اقرأ الصفحات وابنِ المسودة";
  }
};

function fillDraftForm() {
  const d = state.draft;
  $("#f-title").value = d.title || "";
  $("#f-date").value = d.date || "";
  $("#f-author").value = d.author || "";
  $("#conf-badge").textContent = `ثقة القراءة ${d.stats?.mean_conf ?? "—"}%`;
  state.imgIndex = 0;
  state.showOriginal = false;
  $("#btn-toggle-img").textContent = "الأصلية";
  showReviewImage();
}

function showReviewImage() {
  const pages = state.pages;
  if (!pages.length) return;
  const i = Math.min(Math.max(state.imgIndex || 0, 0), pages.length - 1);
  const p = pages[i];
  $("#review-img").src = state.showOriginal ? p.original_url : p.preview_url;
  const many = pages.length > 1 ? ` — صفحة ${i + 1} من ${pages.length}` : "";
  $("#img-caption").textContent = (state.showOriginal
    ? "الصورة الأصلية كما صوّرتها."
    : "الصورة بعد تصحيح المنظور وإزالة الظل.") + many;
  $("#btn-prev").hidden = !many || i === 0;
  $("#btn-next").hidden = !many || i === pages.length - 1;
}

$("#btn-toggle-img").onclick = () => {
  state.showOriginal = !state.showOriginal;
  $("#btn-toggle-img").textContent = state.showOriginal ? "المعالجة" : "الأصلية";
  showReviewImage();
};
$("#btn-prev").onclick = () => { state.imgIndex = Math.max(0, (state.imgIndex || 0) - 1); showReviewImage(); };
$("#btn-next").onclick = () => { state.imgIndex = Math.min(state.pages.length - 1, (state.imgIndex || 0) + 1); showReviewImage(); };

function renderDraft() {
  const d = state.draft;
  const host = $("#draft");
  if (!d) { host.innerHTML = '<p class="muted">لا توجد مسودة. اقرأ الصفحات أولًا.</p>'; return; }
  host.innerHTML = "";

  const summary = document.createElement("div");
  summary.className = "sec-editor";
  summary.innerHTML = `<div class="head"><h3>الملخص التنفيذي</h3></div>
    <textarea data-summary rows="${Math.max(2, d.exec_summary.length)}">${esc(d.exec_summary.join("\n"))}</textarea>
    <p class="muted small">كل سطر يظهر كنقطة. لا تكتب رقمًا غير موجود في الصورة.</p>`;
  summary.querySelector("textarea").oninput = (e) => {
    d.exec_summary = e.target.value.split("\n").filter((x) => x.trim());
  };
  host.appendChild(summary);

  d.sections.forEach((sec, si) => {
    const box = document.createElement("div");
    box.className = "sec-editor";
    const head = document.createElement("div");
    head.className = "head";
    head.innerHTML = `<h3>قسم ${si + 1}</h3>
      <button class="icon-btn" data-del title="حذف القسم">✕</button>`;
    head.querySelector("[data-del]").onclick = () => { d.sections.splice(si, 1); renderDraft(); };
    box.appendChild(head);

    const h = document.createElement("input");
    h.type = "text";
    h.placeholder = "عنوان القسم";
    h.value = sec.heading || "";
    h.oninput = () => (sec.heading = h.value);
    box.appendChild(h);

    sec.paragraphs.forEach((par, pi) => {
      const ta = document.createElement("textarea");
      ta.value = par;
      ta.style.marginTop = "8px";
      ta.oninput = () => (sec.paragraphs[pi] = ta.value);
      box.appendChild(ta);
    });

    if (sec.bullets.length) {
      const ul = document.createElement("div");
      ul.style.marginTop = "8px";
      sec.bullets.forEach((b, bi) => {
        const row = document.createElement("div");
        row.className = "bullet-row";
        row.innerHTML = `<span>•</span>`;
        const ta = document.createElement("textarea");
        ta.value = b;
        ta.oninput = () => (sec.bullets[bi] = ta.value);
        row.appendChild(ta);
        ul.appendChild(row);
      });
      box.appendChild(ul);
    }

    sec.tables.forEach((t) => {
      const table = document.createElement("table");
      table.className = "tbl";
      const mk = (cells, tag) => {
        const tr = document.createElement("tr");
        cells.forEach((c, ci) => {
          const cell = document.createElement(tag);
          const inp = document.createElement("input");
          inp.value = c;
          inp.oninput = () => (cells[ci] = inp.value);
          cell.appendChild(inp);
          tr.appendChild(cell);
        });
        return tr;
      };
      if (t.header?.length) {
        const thead = document.createElement("thead");
        thead.appendChild(mk(t.header, "th"));
        table.appendChild(thead);
      }
      const tbody = document.createElement("tbody");
      t.rows.forEach((r) => tbody.appendChild(mk(r, "td")));
      table.appendChild(tbody);
      box.appendChild(table);
      const flags = [...(t.header || []), ...t.rows.flat()].filter((c) => c.includes("[غير واضح]")).length;
      if (flags) {
        const p = document.createElement("p");
        p.className = "muted small";
        p.innerHTML = `${flags} خلية فيها ${markUnread("[غير واضح]")} — راجعها من الصورة قبل التصدير.`;
        box.appendChild(p);
      }
    });

    host.appendChild(box);
  });
}

$("#f-title").oninput = (e) => { if (state.draft) { state.draft.title = e.target.value; updateFilename(); } };
$("#f-date").oninput = (e) => { if (state.draft) { state.draft.date = e.target.value; updateFilename(); } };
$("#f-author").oninput = (e) => { if (state.draft) state.draft.author = e.target.value; };

$("#btn-to-export").onclick = () => { renderTemplates(); updateFilename(); show("export"); };

/* ---------------- export ---------------- */
function renderTemplates() {
  const host = $("#templates");
  host.innerHTML = "";
  TEMPLATES.forEach((t) => {
    const b = document.createElement("button");
    b.className = "tpl" + (state.template === t.id ? " active" : "");
    b.innerHTML = `<b>${t.name}</b><span>${t.note}</span>`;
    b.onclick = () => { state.template = t.id; renderTemplates(); updateFilename(); };
    host.appendChild(b);
  });
}

function slugify(text) {
  return String(text || "")
    .replaceAll("[غير واضح]", " ")
    .replace(/[\[\]{}<>"'\\/:|#]+/g, " ")
    .replace(/\s+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 60);
}
function updateFilename() {
  const d = state.draft || {};
  const date = d.date || new Date().toISOString().slice(0, 10);
  const slug = slugify(d.title) || "report";
  $("#fname").textContent = `${date}_${slug}.pdf`;
}
updateFilename();

$("#btn-export").onclick = async () => {
  if (!state.draft) { toast("لا توجد مسودة للتصدير."); return; }
  const btn = $("#btn-export");
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span> جاري بناء الـ PDF...';
  try {
    const out = await api("/api/reports/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        draft: state.draft,
        template: state.template,
        report_id: state.reportId,
        options: {
          appendix: $("#opt-appendix").checked,
          page_numbers: $("#opt-pages").checked,
          header_text: $("#opt-header").value.trim(),
        },
      }),
    });
    state.reportId = out.report_id;
    const box = $("#export-result");
    box.hidden = false;
    box.innerHTML = `تم بناء الملف: <code>${esc(out.filename)}</code> (${(out.bytes / 1024).toFixed(0)} كيلوبايت)
      <div style="margin-top:8px"><a href="${out.url}" download="${esc(out.filename)}">تنزيل الـ PDF</a>
      &nbsp;·&nbsp;<a href="${out.url}" target="_blank" rel="noopener">فتح في تاب جديد</a></div>`;
    toast("تم التصدير");
  } catch (err) {
    toast("فشل التصدير: " + err.message, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = "تصدير PDF";
  }
};

/* ---------------- history ---------------- */
async function loadHistory() {
  const ul = $("#history");
  ul.innerHTML = "";
  try {
    const { reports } = await api("/api/reports");
    $("#history-empty").hidden = reports.length > 0;
    reports.forEach((r) => {
      const li = document.createElement("li");
      li.innerHTML = `<div class="meta"><b>${esc(r.title || "بدون عنوان")}</b>
        <span>${esc(r.date || "")} — ${esc(r.filename || "")}</span></div>
        <a href="/files/${r.id}.pdf" target="_blank" rel="noopener">PDF</a>
        <button class="icon-btn" data-open title="إعادة فتح">↻</button>
        <button class="icon-btn" data-del title="حذف">✕</button>`;
      li.querySelector("[data-open]").onclick = async () => {
        const rep = await api(`/api/reports/${r.id}`);
        state.draft = rep.draft;
        state.reportId = rep.id;
        state.template = rep.template || "formal";
        fillDraftForm();
        renderDraft();
        show("review");
      };
      li.querySelector("[data-del]").onclick = async () => {
        await api(`/api/reports/${r.id}`, { method: "DELETE" });
        loadHistory();
      };
      ul.appendChild(li);
    });
  } catch (err) {
    toast("تعذر تحميل السجلات: " + err.message);
  }
}
$("#btn-refresh").onclick = loadHistory;

/* ---------------- boot ---------------- */
// /?report=<id> reopens a saved report (also used for UI previews).
const bootReport = new URLSearchParams(location.search).get("report");
if (bootReport) {
  api(`/api/reports/${bootReport}`).then((rep) => {
    state.draft = rep.draft;
    state.reportId = rep.id;
    state.template = rep.template || "formal";
    const pid = (rep.draft?.page_ids || [])[0];
    if (pid) {
      state.pages = [{ id: pid, preview_url: `/files/${pid}_preview.png`, original_url: `/files/${pid}_original.jpg` }];
    }
    fillDraftForm();
    renderDraft();
    show("review");
  }).catch(() => {});
}
renderPages();
renderTemplates();
api("/api/health").then((h) => {
  if (h.ocr_provider === "tesseract" && !h.tessdata) {
    toast("محرك OCR لا يجد ملفات اللغة — شغّل scripts/get_tessdata.sh", 6000);
  }
}).catch(() => {});
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
