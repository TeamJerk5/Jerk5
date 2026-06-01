#!/usr/bin/env bash
# auto_nlf_ssl_ft.sh — NLF skeleton: in-domain HiCLR SSL pretrain → best-config FT (snatch+CJ).
#
# 목적: v7 "SSL + FT + C=5(elbow_amplify a')" best와 동일 recipe로 NLF 데이터를 태워
#       NLF-SSL-a' vs v7-SSL-a' (apples-to-apples, 스켈레톤 소스만 isolate) 비교.
#
# v7 대비 차이 (사용자 승인 "comparable + AMP" — 속도용, 결과 영향 미미):
#   - SSL: AMP(mixed precision) — fp16 연산, alg/hparam 불변 (~1.5~2x 가속)
#   - SSL: num_workers>0 (augmentation 병렬화, persistent_workers로 Windows respawn 회피)
#   - SSL: 140 epochs (v7 200ep 곡선상 ep120~140에 top1 final의 96~99% — downstream 무영향 예상)
#   - 그 외 SSL alg/aug/bs/lr/queue/momentum/temp/seed 전부 v7과 동일. FT는 v7과 100% 동일 recipe.
#
# detached usage (세션/터미널 종료에도 생존):
#   nohup bash auto_nlf_ssl_ft.sh > auto_nlf_ssl_ft.log 2>&1 &
# 또는 PowerShell Start-Process (아래 런처 참고).

set -u
# non-login bash로 detached 실행 시 MSYS coreutils(/usr/bin: awk,date,grep,sleep)가
# PATH에 없을 수 있음 → 명시적으로 추가 (wandb key 추출/타임스탬프용).
export PATH="/usr/bin:/bin:$PATH"

# 경로는 환경변수로 주입하거나(권장) 아래 기본값을 본인 환경에 맞게 수정하세요.
JERK5="${JERK5_PY:-python}"                         # jerk5 conda env 의 python
WORKTREE="$(cd "$(dirname "$0")" && pwd)"           # = 이 스크립트가 있는 action_recognition/
NLF_DATA_ROOT="${JERK5_DATA_ROOT:-/path/to/nlf_19node_data}"
NLF_CORPUS="$WORKTREE/ssl/corpus/nlf_windows.npz"
SSL_TAG="19node_nlf_v1"
SSL_CKPT="$WORKTREE/ssl/pretrained/hiclr_indomain_stgcnpp_${SSL_TAG}_final.pth"
FT_TAG="19node_nlf_v1_a_prime"
SSL_EPOCHS=140
SSL_WORKERS=4          # probe로 확정 (persistent_workers=True)

cd "$WORKTREE"

# --- NLF data routing: config.py가 JERK5_DATA_ROOT 읽음 (split csv → day5_v5_nlf 스켈레톤) ---
export JERK5_DATA_ROOT="$NLF_DATA_ROOT"

# --- wandb (FT 단계용; SSL 스크립트는 json 로깅만) ---
export WANDB_PROJECT="Jerk5_STGCN_NLF"
export WANDB_ENTITY="${WANDB_ENTITY:-jerk5}"
if [ -z "${WANDB_API_KEY:-}" ]; then
    NETRC="${NETRC:-$HOME/_netrc}"
    if [ -f "$NETRC" ]; then
        WANDB_API_KEY=$(awk '/^machine api.wandb.ai/{f=1; next} f && /^[[:space:]]*password /{print $2; exit}' "$NETRC")
        if [ -n "$WANDB_API_KEY" ]; then
            export WANDB_API_KEY
            echo "[wandb] API key loaded from $NETRC"
        else
            echo "[warn] could not extract WANDB_API_KEY from $NETRC — FT wandb may be offline" >&2
        fi
    else
        echo "[warn] _netrc not found at $NETRC, WANDB_API_KEY unset — FT wandb may be offline" >&2
    fi
fi

if [ ! -f "$NLF_CORPUS" ]; then
    echo "[error] NLF SSL corpus not found: $NLF_CORPUS" >&2
    echo "        먼저: python window_extract_19node.py --data-dir $NLF_DATA_ROOT/../day5_v5_nlf/skeleton_19node --prefix nlf" >&2
    exit 1
fi

# ============================================================
# STAGE 1/3: NLF in-domain HiCLR SSL pretrain
# ============================================================
echo ""
echo "===== STAGE 1/3: NLF SSL pretrain (${SSL_EPOCHS}ep, bs128, lr0.1, nw${SSL_WORKERS}) — $(date) ====="
"$JERK5" -u ssl/scripts/hiclr_pretrain_stgcnpp.py \
    --npz "$NLF_CORPUS" \
    --epochs "$SSL_EPOCHS" \
    --batch-size 128 \
    --lr 0.1 \
    --weight-decay 1e-4 \
    --num-workers "$SSL_WORKERS" \
    --feature-dim 128 \
    --queue-size 2048 \
    --momentum 0.999 \
    --temperature 0.07 \
    --seed 42 \
    --amp \
    --tag "$SSL_TAG"
SSL_EXIT=$?
echo "===== SSL DONE (exit $SSL_EXIT) — $(date) ====="
if [ ! -f "$SSL_CKPT" ]; then
    echo "[error] SSL final ckpt not found: $SSL_CKPT — FT 중단" >&2
    exit 1
fi

# ============================================================
# STAGE 2/3: FT snatch (T=333) — v7 a' recipe와 100% 동일
# ============================================================
echo ""
echo "===== STAGE 2/3: FT snatch (5-fold CV) — $(date) ====="
"$JERK5" main.py \
    --lift snatch \
    --target-T 333 \
    --batch-size 16 \
    --epochs 100 \
    --lr 1e-3 \
    --weight-decay 1e-4 \
    --patience 10 \
    --cv 5 \
    --angle-mode elbow_amplify \
    --pretrained-backbone "$SSL_CKPT" \
    --backbone-lr-ratio 0.1 \
    --backbone-tag stgcn++_19node \
    --simple-run-name \
    --tag "$FT_TAG"
SN_EXIT=$?
echo "===== snatch FT DONE (exit $SN_EXIT) — $(date) ====="

# ============================================================
# STAGE 3/3: FT clean_jerk (T=666) — v7 a' recipe와 100% 동일
# ============================================================
echo ""
echo "===== STAGE 3/3: FT clean_jerk (5-fold CV) — $(date) ====="
"$JERK5" main.py \
    --lift clean_jerk \
    --target-T 666 \
    --batch-size 16 \
    --epochs 100 \
    --lr 1e-3 \
    --weight-decay 1e-4 \
    --patience 10 \
    --cv 5 \
    --angle-mode elbow_amplify \
    --pretrained-backbone "$SSL_CKPT" \
    --backbone-lr-ratio 0.1 \
    --backbone-tag stgcn++_19node \
    --simple-run-name \
    --tag "$FT_TAG"
CJ_EXIT=$?
echo "===== clean_jerk FT DONE (exit $CJ_EXIT) — $(date) ====="

echo ""
echo "===== ALL DONE $(date) ====="
echo "SSL=$SSL_EXIT  snatch=$SN_EXIT  clean_jerk=$CJ_EXIT"
echo "SSL ckpt : $SSL_CKPT"
echo "compare  : NLF-SSL-a' (runs/cv5_*_${FT_TAG}-*) vs v7-SSL-a' (runs/cv5_*_19node_v1_a_prime-*)"
