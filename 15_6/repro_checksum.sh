#!/usr/bin/env bash
# repro_checksum.sh
# 在自有 cubin (cuda_src_ptx.cubin) 的 _Z12checksum_ptx5State 函数上重复 t1 实验:
#   挂 hook, 只 load 不 launch, 往 .text+0x20 写探针 [92 39 ...], dump 同函数 0x20 看 host/gpu.
# 目的: 看 driver/hook 对"被写坏的指令"的反应, 在一个干净的自有小 kernel 上是否复现
#       (跟 torch fatbin 那份 0x4e0->BRA 桩 对比).
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"

# ── 加载 API 开关: API=module (默认, cuModuleLoadData) / API=library (cuLibraryLoadData) ──
API=${API:-module}
case "$API" in
  module)  SRC=${SRC:-repro_loadonly.c};  BIN=${BIN:-./repro_loadonly} ;;
  library) SRC=${SRC:-load_only_lib.c};   BIN=${BIN:-./load_only_lib} ;;
  *) echo "✗ API 只能是 module 或 library (当前: $API)"; exit 1 ;;
esac
echo "✓ 加载 API: $API  (源码 $SRC, 可执行 $BIN)"

CUBIN=${CUBIN:-./cuda_src_ptx.cubin}
[[ -f "$CUBIN" ]] || { echo "✗ 没找到 cubin: $CUBIN (用 CUBIN=xxx.cubin 指定)"; exit 1; }
echo "✓ cubin: $CUBIN ($(stat -c%s "$CUBIN") 字节)"

rm -f "$LOG_DIR"/checksum.log 2>/dev/null

# 编译选定的加载程序 (module 用 repro_loadonly, library 用 load_only_lib)
if [[ ! -x "$BIN" ]]; then
    [[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
    gcc "$SRC" -o "${BIN#./}" -I/usr/local/cuda/include -lcuda \
        -L/usr/local/cuda/lib64/stubs 2>/tmp/build_$$.log \
      || gcc "$SRC" -o "${BIN#./}" -lcuda 2>>/tmp/build_$$.log \
      || { echo "✗ 编译失败:"; cat /tmp/build_$$.log; rm -f /tmp/build_$$.log; exit 1; }
    rm -f /tmp/build_$$.log
    echo "✓ 编译出 $BIN"
fi

KNAME="_Z12checksum_ptx5State"
# WHEX="92 39 0e ea 83 43 16 f1 41 35 35 a2 35 ed 48 17"
WHEX="ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff"   # t1 场景的探针
OFF="0x20"
LOG="$LOG_DIR/checksum.log"

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

echo "════════ [API=$API] 写 [$WHEX] @ $KNAME .text+$OFF, dump 0x20 + 0x9700(BRA目标) ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    FUN_NAME_NEEDED_WRITEN_0="$KNAME" \
    OFFSET_NEEDED_WRITTEN_0="$OFF" \
    NEW_HEX_YOU_WANT_TO_WRITE_0="$WHEX" \
    HOOK_DUMP_FUNC_0="$KNAME" \
    HOOK_DUMP_OFF_0="$OFF" \
    HOOK_DUMP_LEN_0="256" \
    HOOK_DUMP_FUNC_1="$KNAME" \
    HOOK_DUMP_OFF_1="0x9700" \
    HOOK_DUMP_LEN_1="256" \
    HOOK_DUMP_WHEN=load \
    HOOK_LOG_FILE="$LOG" "$BIN" "$CUBIN"

echo ""
echo "════════ 窗口1: 0x20 (被写探针/改写的点) ════════"
grep -E '==== DUMP|host:|gpu :|host!=gpu' "$LOG" | grep -A4 -E '0x00020|off=0x20 ' || \
grep -E '==== DUMP|host:|gpu :|host!=gpu' "$LOG" | head -10

echo ""
echo "════════ 窗口2: 0x9700 (BRA 跳转目标处的桩) ════════"
# 纯读, 多半只有 gpu 行; 两种格式都抓
awk '/off=0x9700/{p=1} p; /==== end/{if(p2)exit; if(p)p2=1}' "$LOG" 2>/dev/null | head -60 || true
grep -E '\+0x097[0-9a-f][0-9a-f]|off=0x9700' "$LOG" | head -40 || \
  echo "  (没抓到 0x9700 段 — 看完整日志)"

echo ""
echo "════════ 关注 0x20 那条 ════════"
echo "  写入(探针): $WHEX"
host=$(awk '/\+0x00020/{f=1;next} f&&/host:/{sub(/.*host:[[:space:]]*/,"");print;exit}' "$LOG" 2>/dev/null)
gpu=$(awk '/\+0x00020/{f=1;next} f&&/gpu :/{sub(/.*gpu :[[:space:]]*/,"");print;exit}' "$LOG" 2>/dev/null)
echo "  host @0x20: ${host:-<未抓到,看上面完整段>}"
echo "  gpu  @0x20: ${gpu:-<未抓到,看上面完整段>}"
echo ""
echo "  判读:"
echo "   · gpu == 探针  -> driver/hook 没动这条 (干净 kernel 上不复现改写)."
echo "   · gpu != 探针 且像 BRA -> 复现了 torch 那份的'改成跳转'现象."
echo "   · 若 dump 里出现别处(如高地址)的桩 -> 跟 0x1200 类似的插桩."
echo ""
echo "  (完整日志: $LOG)"