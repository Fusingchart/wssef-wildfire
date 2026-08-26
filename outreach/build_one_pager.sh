#!/bin/bash
# Render the one-pager and verify nothing was lost.
#
# The layout uses column-fill:auto with a fixed height, which is what keeps the
# whole thing on one page -- but that combination CLIPS overflow silently rather
# than spilling to page 2. So every build checks the page count and greps the
# extracted text for sentinels from the last element of each column. Do not
# change the font size without re-running this.
set -e
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless --disable-gpu --no-sandbox --allow-file-access-from-files \
          --no-pdf-header-footer --print-to-pdf=one_pager.pdf one_pager.html 2>/dev/null

PAGES=$(../.venv/bin/python -c "import re;print(len(re.findall(rb'/Type\s*/Page[^s]',open('one_pager.pdf','rb').read())))")
TXT=$(pdftotext one_pager.pdf - 2>/dev/null)
FAIL=0
[ "$PAGES" = "1" ] || { echo "FAIL: $PAGES pages, expected 1"; FAIL=1; }
while IFS= read -r s; do
  [ -z "$s" ] && continue
  case "$TXT" in *"$s"*) ;; *) echo "FAIL: clipped, missing -> $s"; FAIL=1;; esac
done <<'SENTINELS'
out-of-region
0.927
spreads
retracted
Fuels.
curing
writeup
SENTINELS
[ $FAIL -eq 0 ] && echo "OK: 1 page, all sections present"
exit $FAIL
