#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 style-labels.jsonl 的风格标签合并进 batch-*.json 每条记录，并重建 catalog.json。"""
import json
from pathlib import Path

SITE = Path("D:/wallpaper-hd-site/site")
DATA = SITE / "data"
STATE = Path("D:/wallpaper-hd-site/state")

# 1. 读取风格标签
labels = {}
with open(STATE / "style-labels.jsonl", encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            r = json.loads(line)
            labels[r["id"]] = r["style"]
print("labels:", len(labels))

# 2. 合并进所有 batch
batches = sorted(DATA.glob("batch-*.json"))
count = 0
style_counts = {}
for bp in batches:
    with open(bp, encoding="utf-8") as fh:
        items = json.load(fh)
    for it in items:
        st = labels.get(it["id"], "其他题材")
        it["style"] = st
        style_counts[st] = style_counts.get(st, 0) + 1
        count += 1
    with open(bp, "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False, separators=(",", ":"))
print("updated items:", count, "in", len(batches), "batches")

# 3. 重建 catalog，加 styles 字段
with open(DATA / "catalog.json", encoding="utf-8") as fh:
    cat = json.load(fh)
cat["styles"] = style_counts
with open(DATA / "catalog.json", "w", encoding="utf-8") as fh:
    json.dump(cat, fh, ensure_ascii=False, separators=(",", ":"))
print("catalog styles:", len(style_counts))
for k, v in sorted(style_counts.items(), key=lambda x: -x[1]):
    print("  %s: %d" % (k, v))
