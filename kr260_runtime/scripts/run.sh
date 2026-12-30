#!/usr/bin/env bash
set -euo pipefail

BITFILE="${1:-gemm_system_wrapper.bit}"
BITBASE="$(basename "$BITFILE")"

echo "=========================================="
echo "   KR260 FPGA Bitstream Loader"
echo "=========================================="
echo "Bitstream: $BITFILE"

# Kiểm tra file bitstream
if [ ! -f "$BITFILE" ]; then
    echo "[ERROR] Không tìm thấy file: $BITFILE" >&2
    exit 1
fi

sudo sh -eu -c '
BITFILE="$1"
BITBASE="$2"

echo "[1/4] Setting FPGA manager flags..."
echo 0 > /sys/class/fpga_manager/fpga0/flags

echo "[2/4] Copying bitstream..."
cp "$BITFILE" "/lib/firmware/$BITBASE"

echo "[3/4] Loading bitstream..."
echo "$BITBASE" > /sys/class/fpga_manager/fpga0/firmware

echo "[4/4] Checking FPGA state..."
STATE="$(cat /sys/class/fpga_manager/fpga0/state)"
echo "$STATE"
if [ "$STATE" != "operating" ]; then
    echo "[ERROR] FPGA state is '\''$STATE'\'' (expected '\''operating'\'')" >&2
    exit 1
fi
' _ "$BITFILE" "$BITBASE"

echo "=========================================="
echo "   Done"
echo "=========================================="