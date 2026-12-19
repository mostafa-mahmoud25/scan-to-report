#!/usr/bin/env bash
# Download the Arabic + English Tesseract models used by the offline OCR path.
# tessdata_best is slower than tessdata_fast but reads Arabic/mixed tables far better.
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/assets/tessdata}"
mkdir -p "$DEST"
for f in ara eng osd; do
  echo "→ $f.traineddata"
  curl -fsSL "https://github.com/tesseract-ocr/tessdata_best/raw/main/$f.traineddata" -o "$DEST/$f.traineddata"
done
ls -lh "$DEST"
echo "Done. TESSDATA_DIR=$DEST"
