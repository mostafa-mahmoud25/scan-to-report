"""Build a realistic 'photo of a paper' for demos and tests.

Renders an Arabic/English field report, then degrades it the way a phone camera
does: perspective skew, uneven lighting, soft focus, sensor noise, JPEG.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "samples")

PAGE = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>
@font-face{font-family:'NaskhAr';src:url("FILE_FONT_NASKH")}
@font-face{font-family:'SansAr';src:url("FILE_FONT_SANS")}
@page{size:A4;margin:20mm 18mm}
body{font-family:'NaskhAr';direction:rtl;font-size:11pt;line-height:1.7;color:#111}
h1{font-family:'SansAr';font-size:19pt;margin:0 0 2mm}
h2{font-family:'SansAr';font-size:12.5pt;margin:6mm 0 2mm;border-bottom:.6pt solid #999;padding-bottom:1mm}
.meta{font-family:'SansAr';font-size:9.5pt;color:#444;border-top:1pt solid #111;border-bottom:.5pt solid #bbb;padding:2mm 0;margin-bottom:5mm}
table{border-collapse:collapse;width:100%;font-size:9.5pt;margin:2mm 0 4mm}
th,td{border:.5pt solid #333;padding:1.6mm 2mm}
th{background:#eee;font-family:'SansAr';font-size:9pt}
td.n{text-align:center}
ul,ol{padding:0 6mm 0 0;margin:0 0 3mm}
li{margin-bottom:1.2mm}
</style></head><body>
<h1>تقرير زيارة موقع — أعمال حماية من التآكل</h1>
<div class="meta">التاريخ: 18 ديسمبر 2026 — الموقع: منطقة الخزانات، المرحلة الثانية — المُعد: م. مصطفى محمود</div>
<h2>نطاق العمل</h2>
<ul>
<li>فحص حالة الطلاء الخارجي لعدد 4 خزانات سعة 500 m3 لكل خزان.</li>
<li>قياس سُمك الطلاء الجاف DFT بجهاز القياس المغناطيسي عند 3 نقاط لكل خزان.</li>
<li>مراجعة ظروف التخزين والشحن ومطابقتها مع مواصفة ISO 12944-5.</li>
</ul>
<h2>نتائج القياس</h2>
<table>
<tr><th>الخزان</th><th>المنتج</th><th>السُمك (µm)</th><th>الحالة</th></tr>
<tr><td>Tank 2C</td><td>VpCI-126 film</td><td class="n">250</td><td>مطابق</td></tr>
<tr><td>Tank 4A</td><td>VpCI-126 film</td><td class="n">180</td><td>غير مطابق</td></tr>
<tr><td>Tank 5B</td><td>MCI-2020</td><td class="n">310</td><td>مطابق</td></tr>
<tr><td>Tank 7D</td><td>MCI-2020</td><td class="n">95</td><td>يحتاج إعادة</td></tr>
</table>
<h2>ملاحظات فنية</h2>
<p>تم رصد تغير في لون الغطاء العلوي لخزان Tank 4A مع وجود رطوبة سطحية بنسبة 12.5%، وهو ما يخالف البند 6.2 من المواصفة. أما خزان Tank 7D فالسُمك المقاس أقل من الحد الأدنى المطلوب 120 µm ويحتاج إعادة تطبيق.</p>
<h2>الإجراءات المقترحة</h2>
<ol>
<li>إعادة تطبيق طبقة VpCI-126 على خزان Tank 4A بعد تجفيف السطح.</li>
<li>رفع تقرير معايرة جهاز DFT قبل الزيارة القادمة.</li>
<li>متابعة قراءات الرطوبة أسبوعيًا حتى 25 ديسمبر 2026.</li>
</ol>
</body></html>"""


def main():
    from weasyprint import HTML

    os.makedirs(OUT, exist_ok=True)
    fonts = os.path.join(HERE, "assets", "fonts")
    html = PAGE.replace("FILE_FONT_NASKH", os.path.join(fonts, "NotoNaskhArabic-Regular.ttf")).replace(
        "FILE_FONT_SANS", os.path.join(fonts, "NotoSansArabic-Regular.ttf")
    )
    pdf_path = os.path.join(OUT, "_page.pdf")
    HTML(string=html).write_pdf(pdf_path)

    import subprocess

    subprocess.run(["pdftoppm", "-r", "150", "-png", "-singlefile", pdf_path, os.path.join(OUT, "_page")], check=True)
    clean = cv2.imread(os.path.join(OUT, "_page.png"))
    cv2.imwrite(os.path.join(OUT, "page_clean.png"), clean)

    h, w = clean.shape[:2]
    # perspective: a phone held slightly off-axis
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[38, 54], [w - 16, 18], [w - 46, h - 26], [16, h - 62]])
    m = cv2.getPerspectiveTransform(src, dst)
    big = cv2.warpPerspective(clean, m, (w + 80, h + 90), borderValue=(58, 58, 62))

    hh, ww = big.shape[:2]
    # uneven lighting: a soft shadow from the top-left plus a warm gradient
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    shadow = 1.0 - 0.45 * np.clip((xx / ww) * 0.7 + (yy / hh) * 0.5, 0, 1) ** 1.3
    shade = np.dstack([shadow] * 3)
    big = np.clip(big.astype(np.float32) * shade + 12, 0, 255).astype(np.uint8)
    # soft focus + sensor noise + jpeg
    big = cv2.GaussianBlur(big, (3, 3), 0.6)
    noise = np.random.default_rng(7).normal(0, 4.5, big.shape).astype(np.float32)
    big = np.clip(big.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "photo_input.jpg"), big, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    print("wrote", os.path.join(OUT, "photo_input.jpg"), big.shape)
    for f in ("_page.pdf", "_page.png"):
        try:
            os.remove(os.path.join(OUT, f))
        except OSError:
            pass


if __name__ == "__main__":
    main()
