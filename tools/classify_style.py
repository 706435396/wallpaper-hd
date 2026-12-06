#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 CLIP ONNX 对壁纸做零样本风格分类（看图识别内容）。

输入: site/thumbs/NNNNNN.webp（缩略图即可，速度快）
输出: state/style-labels.jsonl  每行 {"id","style","scores"}
支持断点续传；--limit 用于小样本测试。
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

# 14 个风格类，每类多个英文提示词取平均（CLIP 用英文训练效果更好）
STYLES = {
    "自然风光": ["a photo of majestic mountains, valleys and forests",
               "landscape photograph of hills and lakes",
               "scenery of nature with green fields"],
    "海洋海滩": ["a photo of the ocean, sea waves and beach",
               "coastline with blue water and sand",
               "seascape photograph at the beach"],
    "天空云彩": ["a photo of beautiful sky with clouds",
               "sunset or sunrise sky with colorful clouds",
               "dramatic sky above the horizon"],
    "星空宇宙": ["a photo of starry night sky, galaxy and nebula",
               "milky way stars in space",
               "astronomy photograph of the universe"],
    "城市建筑": ["a photo of city skyline and modern buildings",
               "architecture photograph of skyscrapers",
               "urban cityscape with towers"],
    "夜景霓虹": ["a photo of city at night with bright lights",
               "neon lights on a city street at night",
               "night view of illuminated buildings"],
    "人物肖像": ["a photo of a person, portrait of a woman",
               "photograph of a beautiful young woman",
               "portrait photograph of a human face"],
    "动物萌宠": ["a photo of a cute animal, cat or dog",
               "wildlife photograph of an animal",
               "pet animal portrait"],
    "花卉植物": ["a photo of fresh flowers blooming",
               "botanical photograph of flowers and plants",
               "close up of colorful flowers"],
    "美食甜品": ["a photo of delicious food, dessert or candy",
               "close up photograph of snacks and sweets",
               "appetizing food arrangement"],
    "动漫游戏": ["an anime illustration or cartoon artwork",
               "a screenshot of a video game character",
               "video game poster with digital art"],
    "节日庆典": ["a photo of christmas tree, santa claus and holiday decorations",
               "festival celebration with lights and gifts",
               "christmas and new year greeting card illustration"],
    "极简抽象": ["a minimalist abstract wallpaper with simple shapes",
               "abstract gradient background art",
               "minimal modern design with clean lines"],
    "汽车机车": ["a photo of a luxury car or sports car",
               "motorcycle photograph",
               "vehicle on the road"],
    "其他题材": ["a generic photograph",
               "an ordinary picture",
               "a random photo of something"],
}
STYLE_NAMES = list(STYLES.keys())

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def build_text_embeds(sess, tokenizer):
    """预计算所有提示词的 text embedding，取每类平均后归一化。"""
    prompts = []
    owner = []
    for style, texts in STYLES.items():
        for t in texts:
            # CLIP 标准提示模板
            prompts.append("a photo of " + t.replace("a photo of ", "") + ", a wallpaper")
            owner.append(style)
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77)
    encs = tokenizer.encode_batch(prompts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    out = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    out = out / np.linalg.norm(out, axis=-1, keepdims=True)
    acc = {s: [] for s in STYLE_NAMES}
    for vec, s in zip(out, owner):
        acc[s].append(vec)
    centroids = np.stack([np.mean(acc[s], axis=0) for s in STYLE_NAMES])
    centroids = centroids / np.linalg.norm(centroids, axis=-1, keepdims=True)
    return centroids


def preprocess(path, size=224):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        # center crop to square then resize
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)  # CHW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="D:/wallpaper-hd-site/site")
    ap.add_argument("--models", default="D:/wallpaper-hd-site/models")
    ap.add_argument("--state", default="D:/wallpaper-hd-site/state")
    ap.add_argument("--batch", type=int, default=64, help="推理批大小")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（测试用）")
    ap.add_argument("--thumbs", default="", help="缩略图目录（默认 site/thumbs）")
    ap.add_argument("--out", default="", help="输出 jsonl（默认 state/style-labels.jsonl）")
    args = ap.parse_args()

    site = Path(args.site)
    state = Path(args.state)
    state.mkdir(parents=True, exist_ok=True)
    thumb_dir = Path(args.thumbs) if args.thumbs else (site / "thumbs")
    out_path = Path(args.out) if args.out else (state / "style-labels.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("loading models...", flush=True)
    t0 = time.time()
    so_v = ort.InferenceSession(str(Path(args.models) / "clip-vision" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    so_t = ort.InferenceSession(str(Path(args.models) / "clip-text" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(Path(args.models) / "clip-text" / "tokenizer.json"))
    print("models loaded in %.1fs" % (time.time() - t0), flush=True)

    cen = build_text_embeds(so_t, tok)
    print("text centroids:", cen.shape, flush=True)

    vin = so_v.get_inputs()[0].name
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:
                        pass
    print("already done:", len(done), flush=True)

    files = sorted(thumb_dir.glob("*.webp"))
    if args.limit:
        files = files[:args.limit]
    todo = [f for f in files if f.stem not in done]
    print("to process:", len(todo), flush=True)

    buf = []
    processed = 0
    t0 = time.time()
    fh = open(out_path, "a", encoding="utf-8")
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        arrs = []
        valid = []
        for f in chunk:
            try:
                arrs.append(preprocess(f))
                valid.append(f)
            except Exception:
                pass
        if not arrs:
            continue
        x = np.stack(arrs)
        emb = so_v.run(None, {vin: x})[0]
        emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)
        sims = emb @ cen.T  # [batch, n_styles]
        for f, s in zip(valid, sims):
            order = np.argsort(-s)
            scores = {STYLE_NAMES[j]: round(float(s[j]), 4) for j in order[:3]}
            rec = {"id": f.stem, "style": STYLE_NAMES[int(order[0])], "scores": scores}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            buf.append(rec)
        processed += len(valid)
        fh.flush()
        if processed % 512 < args.batch or processed == len(todo):
            el = time.time() - t0
            print("processed=%d/%d rate=%.1f/s elapsed=%.0fs" %
                  (processed, len(todo), processed / el if el else 0, el), flush=True)
    fh.close()

    # 统计
    counts = {}
    for f in files:
        pass
    with open(out_path, encoding="utf-8") as fh2:
        for line in fh2:
            if line.strip():
                r = json.loads(line)
                counts[r["style"]] = counts.get(r["style"], 0) + 1
    print("DONE total=%d elapsed=%.0fs" % (len(buf), time.time() - t0), flush=True)
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print("  %s: %d" % (k, v), flush=True)


if __name__ == "__main__":
    main()
