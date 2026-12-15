#!/usr/bin/env bash
# gpumet.sh — nsys GPUメトリクス・サンプリング (sudoで実行前提、絶対パス固定)。
set -u
H=/home/jetson
cd "$H/orin-qwen4"
P="$(head -c 8000 "$H/models/wiki.test.raw")"
/usr/local/bin/nsys profile -o /tmp/gpumet --force-overwrite=true \
    --gpu-metrics-device=0 --gpu-metrics-frequency=10000 \
    ./orin-qwen4 -m "$H/models/qwen4-orin/q4_compact" -p "$P" -n 4 \
    --ctx 16384 --reserve-mb 850 --temp 0 > /tmp/gpumet-run.log 2>&1
echo NSYS-DONE
grep -E "Prompt:|Generation:" /tmp/gpumet-run.log
/usr/local/bin/nsys export --type sqlite -o /tmp/gpumet.sqlite /tmp/gpumet.nsys-rep > /dev/null 2>&1
ls -la /tmp/gpumet.nsys-rep /tmp/gpumet.sqlite 2>/dev/null
