#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 9:16 竖版合集转换为静态站资源（与横版分开存放，不改动横版数据）。

输出：
  site/v-images/V00001.webp   1080x1920 WebP q72
  site/v-thumbs/V00001.webp   360x640 WebP q68
  site/data/v-batch-XXX.json  每批 500 条
  site/data/catalog-vertical.json
  state/v-progress.jsonl / state/v-failed.jsonl

源目录只读；过宽的图片用模糊背景补成 9:16，避免硬裁切丢内容。
"""
import argparse
import base64
import io
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

BATCH_SIZE = 500
FULL_SIZE = (1080, 1920)
THUMB_SIZE = (360, 640)


def to_916(im):
    """统一成 9:16：竖图中心裁切，过宽图用模糊底填充。"""
    w, h = im.size
    target = FULL_SIZE[0] / FULL_SIZE[1]
    if w / h > target + 0.02:
        bg = ImageOps.fit(im, FULL_SIZE, Image.LANCZOS, centering=(0.5, 0.5))
        bg = bg.filter(ImageFilter.GaussianBlur(28))
        fw = FULL_SIZE[0]
        fh = int(round(h * fw / w))
        if fh > FULL_SIZE[1]:
            fh = FULL_SIZE[1]
            fw = int(round(w * fh / h))
        fg = im.resize((fw, fh), Image.LANCZOS)
        bg.paste(fg, ((FULL_SIZE[0] - fw) // 2, (FULL_SIZE[1] - fh) // 2))
        return bg
    return ImageOps.fit(im, FULL_SIZE, Image.LANCZOS, centering=(0.5, 0.5))


def process_one(task):
    src_str, site_str, img_id, rel_str = task
    try:
        src, site = Path(src_str), Path(site_str)
        with Image.open(src) as im0:
            im = im0.convert("RGB")
            full = to_916(im)
            full.save(site / "v-images" / (img_id + ".webp"), "WEBP", quality=72, method=4)

            thumb = full.resize(THUMB_SIZE, Image.LANCZOS)
            thumb.save(site / "v-thumbs" / (img_id + ".webp"), "WEBP", quality=68, method=4)

            lq = full.copy()
            lq.thumbnail((18, 32), Image.LANCZOS)
            buf = io.BytesIO()
            lq.save(buf, "WEBP", quality=35, method=4)
            lqip = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "id": img_id,
            "title": "竖版壁纸 " + img_id[1:],
            "orientation": "v",
            "thumb": "v-thumbs/" + img_id + ".webp",
            "full": "v-images/" + img_id + ".webp",
            "lqip": lqip,
            "w": FULL_SIZE[0],
            "h": FULL_SIZE[1],
        }
    except Exception as exc:
        return {"__error__": True, "src": rel_str, "message": repr(exc)}


def build_batches(entries, data_dir):
    batches = []
    for start in range(0, len(entries), BATCH_SIZE):
        chunk = entries[start:start + BATCH_SIZE]
        name = "v-batch-%03d.json" % (start // BATCH_SIZE)
        (data_dir / name).write_text(
            json.dumps(chunk, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        batches.append({"file": name, "count": len(chunk)})
    catalog = {
        "total": len(entries),
        "batchSize": BATCH_SIZE,
        "batches": batches,
        "generatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (data_dir / "catalog-vertical.json").write_text(
        json.dumps(catalog, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return catalog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\Quark\新建文件夹\9：16  竖版")
    ap.add_argument("--out", default="D:/wallpaper-hd-site")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src_root, out_root = Path(args.src), Path(args.out)
    site, state = out_root / "site", out_root / "state"
    data_dir = site / "data"
    for sub in ("v-images", "v-thumbs"):
        (site / sub).mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    files = sorted((f for f in src_root.rglob("*")
                    if f.is_file() and f.suffix.lower() in (".jpg", ".png", ".jpeg")),
                   key=lambda p: str(p).lower())
    progress_path = state / "v-progress.jsonl"
    failed_path = state / "v-failed.jsonl"

    done = set()
    if progress_path.exists():
        with open(progress_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:
                        pass

    tasks = []
    for i, f in enumerate(files):
        img_id = "V%05d" % (i + 1)
        if img_id in done:
            continue
        tasks.append((str(f), str(site), img_id, str(f.relative_to(src_root))))
    if args.limit:
        tasks = tasks[:args.limit]

    print("source=%d already=%d todo=%d workers=%d" %
          (len(files), len(done), len(tasks), args.workers), flush=True)
    t0 = time.time()
    errors = 0
    if tasks:
        with open(progress_path, "a", encoding="utf-8") as pf, \
             open(failed_path, "a", encoding="utf-8") as ff:
            with Pool(processes=args.workers) as pool:
                for n, result in enumerate(pool.imap_unordered(process_one, tasks, chunksize=8), 1):
                    if result.get("__error__"):
                        errors += 1
                        ff.write(json.dumps(result, ensure_ascii=False) + "\n")
                        ff.flush()
                    else:
                        pf.write(json.dumps(result, ensure_ascii=False) + "\n")
                        pf.flush()
                    if n % 500 == 0:
                        el = time.time() - t0
                        print("processed=%d/%d errors=%d rate=%.1f/s elapsed=%.0fs" %
                              (n, len(tasks), errors, n / el if el else 0, el), flush=True)

    entries = []
    with open(progress_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                entries.append(json.loads(line))
    entries.sort(key=lambda e: e["id"])
    catalog = build_batches(entries, data_dir)
    print("DONE total=%d errors=%d elapsed=%.0fs batches=%d" %
          (catalog["total"], errors, time.time() - t0, len(catalog["batches"])), flush=True)


if __name__ == "__main__":
    main()
