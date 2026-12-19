# Scan to Report — من صورة ورقة إلى تقرير PDF عربي

تطبيق ويب يُثبَّت على الشاشة الرئيسية: تصوّر الورقة، يقرأها التطبيق، تراجع الأرقام، ثم تصدّر تقرير PDF منظمًا وقابلًا للبحث.

## التشغيل في 4 خطوات

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_tessdata.sh          # ينزّل ara/eng/osd من tessdata_best
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

افتح `http://localhost:8000` على اللابتوب، أو `http://IP-اللابتوب:8000` من التليفون على نفس الشبكة، ثم من Chrome: «إضافة إلى الشاشة الرئيسية».

> الكاميرا في المتصفح تعمل فقط على HTTPS أو localhost. من التليفون على الشبكة المحلية استخدم «رفع صور»، أو ضع HTTPS عبر tailscale/cloudflared.

## سطر أوامر بدون واجهة

```bash
python3 -m backend.cli samples/photo_input.jpg -o out.pdf --template formal --dump-json draft.json
```

## ما في المشروع

```
backend/
  app.py                 FastAPI: رفع صفحة، قص، قراءة، مسودة، PDF، سجلات
  cli.py                 نفس المسار من الطرفية
  pipeline/preprocess.py اكتشاف الحدود، تصحيح المنظور، إزالة الظل، التباين
  pipeline/table.py      اكتشاف الجداول: صناديق، صفوف، أعمدة (خطوط + فراغات)
  pipeline/ocr.py        Tesseract عربي+إنجليزي، قراءة خلية بخلية، [غير واضح]
  pipeline/structure.py  ترتيب المسودة + فحص الأرقام + LLM اختياري
  pipeline/pdf.py        Jinja2 + WeasyPrint
  pipeline/naming.py     اسم الملف من العنوان والتاريخ
  pipeline/store.py      SQLite للسجلات
  templates/             base + 3 قوالب: formal, field, summary
frontend/                PWA بدون build: index.html, app.js, styles.css, sw.js
assets/fonts/            Noto Naskh Arabic + Noto Sans Arabic + Noto Sans (OFL)
scripts/get_tessdata.sh  تنزيل نماذج اللغة
scripts/make_sample_photo.py  توليد صورة اختبار واقعية (منظور + ظل + ضوضاء)
samples/                 صورة الإدخال، PDF لثلاثة قوالب، صور قبل/بعد، صور الواجهة
```

## كيف يقرأ الجداول

1. تحويل الصورة إلى حبر/ورق، ثم استخراج الخطوط الأفقية والرأسية.
2. صندوق الجدول = أكبر شبكة ليست صفحة كاملة. الصفوف من الخطوط الأفقية.
3. كل صف يُقرأ كسطر واحد (`--psm 7`) بعد تكبيره، ثم تُوزَّع كلماته على الأعمدة بإحداثياتها.
4. الأعمدة تأتي من الخطوط الرأسية، وتُثبَّت على أقرب فراغ حبر حقيقي.
5. الجدول العربي يُعكس ترتيب أعمدته ليقرأ من اليمين.
6. أي كلمة ثقتها أقل من `OCR_CONF_MIN` (أو رقم أقل من `OCR_CONF_NUMBER`) تُستبدل بـ `[غير واضح]`.

## متغيرات البيئة

انظر `.env.example`. الافتراضي يعمل بلا أي مفتاح:

- `OCR_PROVIDER=tesseract` (أو `vision-llm` مع `VISION_API_KEY`)
- `LLM_API_KEY` اختياري لتحسين ترتيب المسودة (كل رقم يُفحص مقابل النص قبل قبوله)
- `TESSDATA_DIR` مجلد ملفات اللغة

## الترخيص والخطوط

الخطوط من Noto (SIL Open Font License 1.1) وهي مضمّنة في `assets/fonts/` لضمان ظهور العربي في أي جهاز.
