#!/usr/bin/env bash
# Download Kaggle run outputs (results CSV/plots and checkpoints).
# Usage: KAGGLE_USERNAME=<user> notebooks/fetch_from_kaggle.sh [phase1|phase3]
set -euo pipefail
cd "$(dirname "$0")/.."
PHASE="${1:-phase3}"
case "$PHASE" in
  phase1) SLUG="waterbirds-phase-1-erm" ;;
  phase3) SLUG="waterbirds-phase-3-robust-compression" ;;
  *)
    echo "Usage: $0 [phase1|phase3]"
    exit 1
    ;;
esac
KAGGLE_BIN="$(command -v kaggle || python3 -c "import site,os;print(os.path.join(site.USER_BASE,'bin','kaggle'))")"
[ -x "$KAGGLE_BIN" ] || { echo "kaggle CLI not found"; exit 1; }
USER_NAME="${KAGGLE_USERNAME:-$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null || true)}"
[ -n "$USER_NAME" ] || { echo "Set KAGGLE_USERNAME=<your kaggle username>"; exit 1; }
KERNEL="$USER_NAME/$SLUG"
"$KAGGLE_BIN" kernels status "$KERNEL"
rm -rf kaggle_output && mkdir -p kaggle_output
"$KAGGLE_BIN" kernels output "$KERNEL" -p kaggle_output
mkdir -p results checkpoints
find kaggle_output -maxdepth 6 -path "*results/*" -type f \( -name "*.csv" -o -name "*.png" -o -name "*.json" \) -exec cp {} results/ \;
find kaggle_output -maxdepth 6 -path "*checkpoints/*" -type f \( -name "erm_seed*.pt" -o -name "gdro_seed*.pt" \) -exec cp {} checkpoints/ \;
ls -la results checkpoints
echo
echo "To publish results:  git add results && git commit -m 'Add $PHASE Kaggle results' && git push"
