#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已有 CLIP 标签重排标题，不重跑图片推理。"""
import argparse
import json
from pathlib import Path

from regenerate_names_v2 import compose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="D:/wallpaper-hd-site/state")
    ap.add_argument("--labels", default="name-labels-v2.jsonl")
    args = ap.parse_args()

    path = Path(args.state) / args.labels
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                r["title"], r["titleZh"] = compose(
                    r["id"], r["style"], r["subject_en"], r["subject_zh"],
                    r["attrs"], r["color_en"], r["color_zh"])
                rows.append(r)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("recomposed:", len(rows))
    for r in rows[:6]:
        print("  EN:", r["title"])
        print("  ZH:", r["titleZh"])


if __name__ == "__main__":
    main()
