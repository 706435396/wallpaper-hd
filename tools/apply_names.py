#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把命名标签写回站点 batch JSON。

--names 可指定 state/name-labels.jsonl（v1 模板）或
state/name-labels-v2.jsonl（v2 差异化句式，含 title/titleZh，优先使用）。
同时移除已下线的 category 字段，并清理 catalog.json 的 categories 计数。
"""
import argparse
import json
from pathlib import Path

STYLE_EN = {
    "动漫游戏": "Anime & Game",
    "人物肖像": "Portrait",
    "自然风光": "Nature",
    "其他题材": "Other",
    "海洋海滩": "Ocean & Beach",
    "天空云彩": "Sky & Clouds",
    "汽车机车": "Cars & Moto",
    "美食甜品": "Food & Dessert",
    "花卉植物": "Flowers & Plants",
    "夜景霓虹": "Night & Neon",
    "节日庆典": "Festival",
    "城市建筑": "City & Architecture",
    "星空宇宙": "Galaxy & Space",
    "极简抽象": "Minimal & Abstract",
    "动物萌宠": "Animals & Pets",
}


def read_jsonl(path):
    out = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    r = json.loads(line)
                    out[r["id"]] = r
                except Exception:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="D:/wallpaper-hd-site/site")
    ap.add_argument("--state", default="D:/wallpaper-hd-site/state")
    ap.add_argument("--names", default="name-labels.jsonl")
    ap.add_argument("--pattern", default="batch-*.json", help="要写回的 batch 文件通配")
    ap.add_argument("--catalog", default="catalog.json", help="要清理 categories 的 catalog 文件")
    ap.add_argument("--styles", default="style-labels.jsonl", help="风格标签 jsonl")
    args = ap.parse_args()

    site = Path(args.site)
    state = Path(args.state)
    names_path = Path(args.names)
    if not names_path.is_absolute():
        names_path = state / names_path
    names = read_jsonl(names_path)
    styles_path = Path(args.styles)
    if not styles_path.is_absolute():
        styles_path = state / styles_path
    styles = read_jsonl(styles_path)
    print("name records:", len(names), "style records:", len(styles), flush=True)
    if not names:
        raise SystemExit("no name labels found")

    total = 0
    missing = 0
    samples = []
    for batch in sorted((site / "data").glob(args.pattern)):
        items = json.loads(batch.read_text(encoding="utf-8"))
        for item in items:
            iid = str(item["id"])
            rec = names.get(iid)
            if not rec:
                missing += 1
                rec = {"subject_en": "Wallpaper", "subject_zh": "壁纸"}
            style = rec.get("style") or item.get("style") or styles.get(iid, {}).get("style") or "其他题材"
            item["style"] = style
            if rec.get("title") and rec.get("titleZh"):
                item["title"] = rec["title"]
                item["titleZh"] = rec["titleZh"]
            else:
                style_en = STYLE_EN.get(style, style)
                item["title"] = "%s · %s Wallpaper #%s" % (rec["subject_en"], style_en, iid)
                item["titleZh"] = "%s · %s壁纸 #%s" % (rec["subject_zh"], style, iid)
            item.pop("category", None)
            total += 1
            if len(samples) < 8:
                samples.append((item["title"], item["titleZh"]))
        batch.write_text(json.dumps(items, ensure_ascii=False, separators=(",", ":")),
                         encoding="utf-8")

    cat_path = site / "data" / args.catalog
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    cat.pop("categories", None)
    cat_path.write_text(json.dumps(cat, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")

    print("rewritten items:", total, "missing labels:", missing, flush=True)
    print("samples:", flush=True)
    for en, zh in samples:
        print("  EN:", en)
        print("  ZH:", zh)


if __name__ == "__main__":
    main()
