#!/usr/bin/env bash
# Push phase1_kaggle.ipynb or phase3_kaggle.ipynb to Kaggle as a PRIVATE GPU notebook.
# Usage: KAGGLE_USERNAME=<user> notebooks/push_to_kaggle.sh [phase1|phase3|sweep]
# Needs a Kaggle API token: ~/.kaggle/access_token (KGAT_...) or ~/.kaggle/kaggle.json.
set -euo pipefail
cd "$(dirname "$0")"
PHASE="${1:-phase3}"
case "$PHASE" in
  phase1)
    NB="phase1_kaggle.ipynb"
    META="kernel-metadata.json"
    SLUG="waterbirds-phase-1-erm"
    ;;
  phase3)
    NB="phase3_kaggle.ipynb"
    META="kernel-metadata-phase3.json"
    SLUG="waterbirds-phase-3-robust-compression"
    ;;
  sweep)
    NB="phase3_unstructured_sweep.ipynb"
    META="kernel-metadata-sweep.json"
    SLUG="waterbirds-unstructured-sweep"
    ;;
  *)
    echo "Usage: $0 [phase1|phase3|sweep]"
    exit 1
    ;;
esac
KAGGLE_BIN="$(command -v kaggle || python3 -c "import site,os;print(os.path.join(site.USER_BASE,'bin','kaggle'))")"
[ -x "$KAGGLE_BIN" ] || { echo "kaggle CLI not found"; exit 1; }
USER_NAME="${KAGGLE_USERNAME:-$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null || true)}"
[ -n "$USER_NAME" ] || { echo "Set KAGGLE_USERNAME=<your kaggle username>"; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$NB" "$tmp/"
sed "s/KAGGLE_USERNAME/$USER_NAME/" "$META" > "$tmp/kernel-metadata.json"
"$KAGGLE_BIN" kernels push -p "$tmp" --accelerator NvidiaTeslaT4
echo "Status:  $KAGGLE_BIN kernels status $USER_NAME/$SLUG"
echo "Outputs: $KAGGLE_BIN kernels output $USER_NAME/$SLUG -p ../kaggle_output"
