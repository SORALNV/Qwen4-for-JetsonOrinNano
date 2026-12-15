#!/usr/bin/env python3
# gpumet_query.py — nsys sqlite の GPU メトリクス利用率を集計 (prefill全体の平均)。
import sqlite3

db = sqlite3.connect("/tmp/gpumet4.sqlite")
names = {}
try:
    for row in db.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS"):
        names[row[0]] = row[1]
except Exception:
    pass
if not names:
    cols = [r[1] for r in db.execute("PRAGMA table_info(TARGET_INFO_GPU_METRICS)")]
    print("info cols:", cols)

cols = [r[1] for r in db.execute("PRAGMA table_info(GPU_METRICS)")]
print("metric cols:", cols)

# (metricId, avg, max) を集計
q = f"SELECT metricId, AVG(value), MAX(value) FROM GPU_METRICS GROUP BY metricId"
rows = list(db.execute(q))
print(f"{'metric':<44} {'avg%':>8} {'max%':>8}")
for mid, avg, mx in sorted(rows, key=lambda r: -(r[1] or 0)):
    label = names.get(mid, str(mid))
    print(f"{label:<44} {avg:8.1f} {mx:8.1f}")
