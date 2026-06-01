#!/usr/bin/env bash
# auto_nlf_ft_ramp.sh
# NLF SSL-pretrained backbone + best-config FT, angle-mode = elbow_amplify_ramp
# (linear ramp 140-170, C=5). SSL은 기존 NLF ckpt 재사용 (재학습 skip).
# 기존 elbow_amplify(a') 와 100% 동일 recipe — angle-mode/tag만 차이 → wandb 직접 비교.
#
# detached usage:
#   nohup bash auto_nlf_ft_ramp.sh > runs/ft_ramp.log 2>&1 &
set -u
export PATH="/usr/bin:/bin:$PATH"

# 경로는 환경변수로 주입하거나(권장) 아래 기본값을 본인 환경에 맞게 수정하세요.
JERK5="${JERK5_PY:-python}"                         # jerk5 conda env 의 python
WORKTREE="$(cd "$(dirname "$0")" && pwd)"           # = 이 스크립트가 있는 action_recognition/
NLF_DATA_ROOT="${JERK5_DATA_ROOT:-/path/to/nlf_19node_data}"
SSL_CKPT="$WORKTREE/ssl/pretrained/hiclr_indomain_stgcnpp_19node_nlf_v1_final.pth"
FT_TAG="19node_nlf_v1_ramp140_170"

cd "$WORKTREE"
export JERK5_DATA_ROOT="$NLF_DATA_ROOT"
export WANDB_PROJECT="Jerk5_STGCN_NLF"
export WANDB_ENTITY="${WANDB_ENTITY:-jerk5}"
if [ -z "${WANDB_API_KEY:-}" ]; then
    NETRC="${NETRC:-$HOME/_netrc}"
    if [ -f "$NETRC" ]; then
        WANDB_API_KEY=$(awk '/^machine api.wandb.ai/{f=1; next} f && /^[[:space:]]*password /{print $2; exit}' "$NETRC")
        export WANDB_API_KEY
        echo "[wandb] API key loaded from $NETRC (len=${#WANDB_API_KEY})"
    else
        echo "[warn] _netrc not found at $NETRC — wandb may be offline" >&2
    fi
fi

if [ ! -f "$SSL_CKPT" ]; then
    echo "[error] SSL ckpt not found: $SSL_CKPT" >&2
    exit 1
fi
echo "[cfg] angle-mode=elbow_amplify_ramp  tag=$FT_TAG"
echo "[cfg] data=$NLF_DATA_ROOT"
echo "[cfg] SSL ckpt=$SSL_CKPT"

echo ""
echo "===== FT snatch (T=333, ramp140-170) — $(date) ====="
"$JERK5" main.py \
    --lift snatch --target-T 333 --batch-size 16 --epochs 100 \
    --lr 1e-3 --weight-decay 1e-4 --patience 10 --cv 5 \
    --angle-mode elbow_amplify_ramp \
    --pretrained-backbone "$SSL_CKPT" --backbone-lr-ratio 0.1 \
    --backbone-tag stgcn++_19node --simple-run-name --tag "$FT_TAG"
SN=$?
echo "===== snatch DONE (exit $SN) — $(date) ====="

echo ""
echo "===== FT clean_jerk (T=666, ramp140-170) — $(date) ====="
"$JERK5" main.py \
    --lift clean_jerk --target-T 666 --batch-size 16 --epochs 100 \
    --lr 1e-3 --weight-decay 1e-4 --patience 10 --cv 5 \
    --angle-mode elbow_amplify_ramp \
    --pretrained-backbone "$SSL_CKPT" --backbone-lr-ratio 0.1 \
    --backbone-tag stgcn++_19node --simple-run-name --tag "$FT_TAG"
CJ=$?
echo "===== clean_jerk DONE (exit $CJ) — $(date) ====="

echo ""
echo "===== ALL DONE $(date) — snatch=$SN clean_jerk=$CJ — tag=$FT_TAG ====="
echo "compare on wandb (project Jerk5_STGCN_NLF):"
echo "  ramp : tag=$FT_TAG"
echo "  a'   : tag=19node_nlf_v1_a_prime  (log-inverse)"
