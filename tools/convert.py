#!/usr/bin/env python3
"""批量把 4K 壁纸合集转换成 WebP 静态站点资源。

输出结构：
  site/images/{id}.webp      原图（4K 保留原尺寸，2K 降到长边 1920，其余保持）
  site/thumbs/{id}.webp      640x360 缩略图
  site/data/catalog.json     全局索引（总数、分类、批次列表）
  site/data/batch-XXX.json   每批 500 条，含 LQIP base64
  state/progress.jsonl       已完成条目（断点续传）
  state/failed.jsonl         失败记录

只读取源目录，不修改、不删除任何源文件。
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageOps

BATCH_SIZE = 500


def make_title(name):
    stem = Path(name).stem
    stem = re.sub(r"^公众号【[^】]*】", "", stem)
    stem = stem.strip()
    if stem.isdigit():
        return "壁纸 " + stem
    return stem or "壁纸"


def make_category(rel):
    parts = rel.parts
    top = parts[0]
    if "合集" in top and len(parts) >= 2:
        return parts[1]
    m = re.search(r"】\s*(\d+)", top)
    if m:
        return "合集 " + m.group(1)
    return top


def process_one(task):
    """worker：处理单张图片，返回 metadata 条目 dict 或 None。"""
    src_str, out_str, img_id, rel_str, title, category = task
    try:
        src = Path(src_str)
        out = Path(out_str)
        with Image.open(src) as im0:
            im = im0.convert("RGB")
            w, h = im.size

            full = im
            if w >= 3840 or h >= 3840:
                pass
            elif max(w, h) > 1920:
                full = im.copy()
                full.thumbnail((1920, 1920), Image.LANCZOS)

            full_path = out / "images" / (img_id + ".webp")
            full.save(full_path, "WEBP", quality=80, method=4)

            thumb = ImageOps.fit(im, (640, 360), Image.LANCZOS, centering=(0.5, 0.5))
            thumb_path = out / "thumbs" / (img_id + ".webp")
            thumb.save(thumb_path, "WEBP", quality=75, method=4)

            lq = im.copy()
            lq.thumbnail((32, 18), Image.LANCZOS)
            buf = io.BytesIO()
            lq.save(buf, "WEBP", quality=35, method=4)
            lqip = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "id": img_id,
            "title": title,
            "category": category,
            "thumb": "thumbs/" + img_id + ".webp",
            "full": "images/" + img_id + ".webp",
            "lqip": lqip,
            "w": w,
            "h": h,
        }
    except Exception as exc:
        return {"__error__": True, "src": rel_str, "message": repr(exc)}


def build_batches(entries, data_dir, batch_size):
    """把全部条目写成分批 JSON + catalog。"""
    data_dir.mkdir(parents=True, exist_ok=True)
    batches = []
    total = len(entries)
    for start in range(0, total, batch_size):
        chunk = entries[start:start + batch_size]
        name = "batch-%03d.json" % (start // batch_size)
        with open(data_dir / name, "w", encoding="utf-8") as fh:
            json.dump(chunk, fh, ensure_ascii=False, separators=(",", ":"))
        batches.append({"file": name, "count": len(chunk)})

    categories = {}
    for e in entries:
        categories[e["category"]] = categories.get(e["category"], 0) + 1

    catalog = {
        "total": total,
        "batchSize": batch_size,
        "batches": batches,
        "categories": categories,
        "generatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(data_dir / "catalog.json", "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, ensure_ascii=False, separators=(",", ":"))
    return catalog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="源壁纸目录（只读）")
    ap.add_argument("--out", required=True, help="站点输出根目录")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张，0 表示全部（测试用）")
    args = ap.parse_args()

    src_root = Path(args.src)
    out_root = Path(args.out)
    state_dir = out_root / "state"
    data_dir = out_root / "site" / "data"
    for sub in ("images", "thumbs"):
        (out_root / "site" / sub).mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    files = [f for f in src_root.rglob("*")
             if f.is_file() and f.suffix.lower() in (".jpg", ".png")]
    files.sort(key=lambda p: str(p).lower())

    progress_path = state_dir / "progress.jsonl"
    failed_path = state_dir / "failed.jsonl"

    # 已完成的 ID 集合，用于跳过（断点续传）
    completed_ids = set()
    if progress_path.exists():
        with open(progress_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        completed_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass

    tasks = []
    for i, f in enumerate(files):
        img_id = "%06d" % (i + 1)
        if img_id in completed_ids:
            continue
        rel = f.relative_to(src_root)
        tasks.append((str(f), str(out_root / "site"), img_id,
                      str(rel), make_title(f.name), make_category(rel)))

    # --limit 限制本次最多处理张数；配合分批执行避免后台进程被回收
    if args.limit:
        tasks = tasks[:args.limit]

    print("remaining_tasks=%d already_done=%d workers=%d" % (len(tasks), len(completed_ids), args.workers), flush=True)

    if not tasks:
        print("all done, rebuilding batches only", flush=True)
        entries = []
        with open(progress_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    entries.append(json.loads(line))
        entries.sort(key=lambda e: e["id"])
        catalog = build_batches(entries, data_dir, BATCH_SIZE)
        print("catalog rebuilt: total=%d categories=%d" % (catalog["total"], len(catalog["categories"])), flush=True)
        return

    t0 = time.time()
    processed = 0
    errors = 0
    with open(progress_path, "a", encoding="utf-8") as pf, \
         open(failed_path, "a", encoding="utf-8") as ff:
        with Pool(processes=args.workers) as pool:
            for result in pool.imap_unordered(process_one, tasks, chunksize=8):
                processed += 1
                if result and result.get("__error__"):
                    errors += 1
                    ff.write(json.dumps(result, ensure_ascii=False) + "\n")
                    ff.flush()
                elif result:
                    pf.write(json.dumps(result, ensure_ascii=False) + "\n")
                    pf.flush()
                if processed % 500 == 0:
                    elapsed = time.time() - t0
                    rate = processed / elapsed if elapsed else 0
                    print("processed=%d/%d errors=%d rate=%.1f/s elapsed=%.0fs"
                          % (processed, len(tasks), errors, rate, elapsed), flush=True)

    entries = []
    with open(progress_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                entries.append(json.loads(line))
    entries.sort(key=lambda e: e["id"])
    catalog = build_batches(entries, data_dir, BATCH_SIZE)
    overall = len(completed_ids) + processed - errors
    print("DONE batch=%d/remaining=%d total_done=%d errors=%d elapsed=%.0fs categories=%d"
          % (processed, len(tasks), overall, errors, time.time() - t0, len(catalog["categories"])), flush=True)


if __name__ == "__main__":
    main()
