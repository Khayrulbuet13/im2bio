#!/bin/bash
# Verify SAM3 dependencies dataset integrity

set -e

echo "=========================================="
echo "SAM3 Dependencies Verification"
echo "=========================================="

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${BASE_DIR}/sam3_dependencies"

ERRORS=0

# Check if dataset directory exists
if [ ! -d "${DATASET_DIR}" ]; then
    echo "❌ ERROR: Dataset directory not found: ${DATASET_DIR}"
    echo "   Run: bash download_sam3_dependencies.sh"
    exit 1
fi

echo ""
echo "Checking dataset structure..."

# Check wheels directory
echo -n "  [1/5] Wheels directory... "
if [ -d "${DATASET_DIR}/wheels" ]; then
    WHEEL_COUNT=$(ls -1 "${DATASET_DIR}/wheels"/*.whl 2>/dev/null | wc -l)
    if [ "${WHEEL_COUNT}" -ge 3 ]; then
        echo "✓ (${WHEEL_COUNT} wheels)"
    else
        echo "❌ Found ${WHEEL_COUNT} wheels, expected at least 3"
        ERRORS=$((ERRORS + 1))
    fi
else
    echo "❌ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Check specific wheels
echo -n "  [2/5] decord wheel... "
if ls "${DATASET_DIR}/wheels"/decord-*.whl 1> /dev/null 2>&1; then
    echo "✓"
else
    echo "❌ Not found"
    ERRORS=$((ERRORS + 1))
fi

echo -n "  [3/5] pycocotools wheel... "
if ls "${DATASET_DIR}/wheels"/pycocotools-*.whl 1> /dev/null 2>&1; then
    echo "✓"
else
    echo "❌ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Check SAM3 package
echo -n "  [4/5] SAM3 package... "
if [ -d "${DATASET_DIR}/sam3_package" ] && ([ -f "${DATASET_DIR}/sam3_package/setup.py" ] || [ -f "${DATASET_DIR}/sam3_package/pyproject.toml" ]); then
    echo "✓"
else
    echo "❌ Not found or incomplete"
    ERRORS=$((ERRORS + 1))
fi

# Check BPE vocabulary
echo -n "  [5/5] BPE vocabulary... "
BPE_PATH="${DATASET_DIR}/sam3_package/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
if [ -f "${BPE_PATH}" ]; then
    BPE_SIZE=$(stat -f%z "${BPE_PATH}" 2>/dev/null || stat -c%s "${BPE_PATH}" 2>/dev/null)
    if [ "${BPE_SIZE}" -gt 1000000 ]; then
        echo "✓ ($(echo "scale=2; ${BPE_SIZE}/1024/1024" | bc)MB)"
    else
        echo "❌ File too small (${BPE_SIZE} bytes)"
        ERRORS=$((ERRORS + 1))
    fi
else
    echo "❌ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Summary
echo ""
echo "=========================================="
if [ "${ERRORS}" -eq 0 ]; then
    echo "✅ All checks passed!"
    echo "=========================================="
    echo ""
    echo "Dataset contents:"
    ls -lh "${DATASET_DIR}/wheels"/*.whl 2>/dev/null | awk '{print "  - " $9 " (" $5 ")"}'
    echo ""
    echo "Total size: $(du -sh "${DATASET_DIR}" | cut -f1)"
    echo ""
    echo "Next step:"
    echo "  Run: python test_notebook_offline.py"
    echo "=========================================="
    exit 0
else
    echo "❌ Verification failed with ${ERRORS} error(s)"
    echo "=========================================="
    echo ""
    echo "Please run: bash download_sam3_dependencies.sh"
    exit 1
fi

