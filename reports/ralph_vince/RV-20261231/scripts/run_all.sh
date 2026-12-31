#!/usr/bin/env bash
# Полный перезапуск. Нужны AN (корень AlfaNadzor), RV_WORK (папка кэша), AN_BIN (команда alfanadzor); RV_CHROMIUM — по желанию.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p "$RV_WORK" ../tables ../raw_results/cli ../figures; export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 PYTHONHASHSEED=0; PY=${PY:-python}
FROM=${FROM:-core}; go=0                                        # FROM=mc — продолжить с этого шага
for s in core check controls stats deps f mc capital stress robust regimes portfolio profiles cautious book cli figures report; do
  [ "$s" = "$FROM" ] && go=1; [ $go = 1 ] || continue
  echo "== $(date -u +%T) vince_$s"; "$PY" "vince_$s.py"
done
"$PY" vince_verify.py
