#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按「画面内容 + 风格」重新生成每张壁纸的中英文名称。

- 视觉主体：CLIP zero-shot，候选按已有风格标签限定，减少跨界误判。
- 名称格式：英文 "Snowy Mountains · Nature Wallpaper #000123"
            中文 "雪山 · 自然风光壁纸 #000123"
- 支持断点续传，输出 state/name-labels.jsonl。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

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

# 每个风格下只在这些主体里选，名称更 coherent。
# 元组：(英文主体, 中文主体, [CLIP 英文提示词])
SUBJECTS = {
    "自然风光": [
        ("Snowy Mountains", "雪山", ["a photo of snow-capped mountains", "majestic snowy mountain peaks"]),
        ("Green Valley", "绿色山谷", ["a photo of a green valley and hills", "lush green mountain valley"]),
        ("Forest", "森林", ["a photo of a dense green forest", "sunlight through forest trees"]),
        ("Mountain Lake", "山间湖泊", ["a photo of a calm mountain lake", "lake reflecting mountains"]),
        ("Waterfall", "瀑布", ["a photo of a waterfall in nature", "cascading waterfall in a forest"]),
        ("Desert Dunes", "沙漠沙丘", ["a photo of desert sand dunes", "golden sand dunes"]),
        ("Grassland", "草原", ["a photo of a wide green grassland", "open prairie landscape"]),
        ("Autumn Leaves", "秋叶", ["a photo of autumn leaves and golden trees", "fall foliage forest"]),
        ("Cherry Blossoms", "樱花", ["a photo of blooming cherry blossom trees", "pink cherry blossoms"]),
        ("Snowfield", "雪原", ["a photo of a snowy field in winter", "winter landscape covered in snow"]),
    ],
    "海洋海滩": [
        ("Ocean Waves", "海浪", ["a photo of blue ocean waves", "sea waves rolling to the shore"]),
        ("Sandy Beach", "沙滩", ["a photo of a sandy beach and sea", "tropical beach shoreline"]),
        ("Tropical Island", "热带岛屿", ["a photo of a tropical island with palm trees", "small island in blue sea"]),
        ("Sunset over Sea", "海上日落", ["a photo of sunset over the ocean", "golden sunset at the beach"]),
        ("Sea Cliffs", "海岸悬崖", ["a photo of sea cliffs and coastline", "rocky coastline by the sea"]),
        ("Coral Reef", "珊瑚礁", ["a photo of an underwater coral reef", "colorful underwater sea life"]),
        ("Harbor", "港湾", ["a photo of a harbor with boats", "fishing harbor by the sea"]),
    ],
    "天空云彩": [
        ("Sunset Sky", "晚霞", ["a photo of a colorful sunset sky", "orange and pink sunset clouds"]),
        ("Sunrise Sky", "朝霞", ["a photo of a sunrise sky", "soft pink sunrise clouds"]),
        ("White Clouds", "白云", ["a photo of fluffy white clouds in blue sky", "blue sky with white clouds"]),
        ("Dramatic Clouds", "乌云", ["a photo of dramatic dark clouds", "storm clouds in the sky"]),
        ("Rainbow", "彩虹", ["a photo of a rainbow in the sky", "rainbow after the rain"]),
        ("Clear Blue Sky", "晴朗蓝天", ["a photo of a clear blue sky", "bright blue sky with soft light"]),
    ],
    "星空宇宙": [
        ("Milky Way", "银河", ["a photo of the milky way galaxy", "starry night with the milky way"]),
        ("Starry Sky", "星空", ["a photo of a starry night sky", "countless stars in the night sky"]),
        ("Nebula", "星云", ["a photo of a colorful nebula in space", "deep space nebula clouds"]),
        ("Full Moon", "满月", ["a photo of a full moon in the night sky", "bright moon in a dark sky"]),
        ("Aurora", "极光", ["a photo of the aurora borealis", "northern lights in the night sky"]),
        ("Distant Planet", "远方行星", ["a photo of a planet in space", "planet surface seen from space"]),
    ],
    "城市建筑": [
        ("City Skyline", "城市天际线", ["a photo of a city skyline", "modern city skyline at dusk"]),
        ("Skyscrapers", "摩天大楼", ["a photo of skyscrapers and tall buildings", "modern office towers"]),
        ("City Street", "城市街道", ["a photo of a city street", "urban street with buildings"]),
        ("Bridge", "桥梁", ["a photo of a large bridge in a city", "city bridge at night"]),
        ("Ancient Temple", "古寺", ["a photo of an ancient temple architecture", "traditional temple building"]),
        ("Old Castle", "古堡", ["a photo of an old castle", "historic castle architecture"]),
        ("Metro Station", "地铁站", ["a photo of a modern metro station interior", "subway station platforms"]),
    ],
    "夜景霓虹": [
        ("Neon Street", "霓虹街道", ["a photo of neon signs on a city street at night", "bright neon lights at night"]),
        ("Night City", "城市夜景", ["a photo of a city skyline at night", "illuminated city at night"]),
        ("Light Trails", "车流光轨", ["a photo of long exposure light trails on a road", "night traffic light trails"]),
        ("Rainy Night", "雨夜", ["a photo of a rainy city street at night", "rain reflections on a night street"]),
        ("Ferris Wheel", "摩天轮", ["a photo of a ferris wheel at night", "illuminated ferris wheel"]),
    ],
    "人物肖像": [
        ("Young Woman", "年轻女性", ["a portrait photo of a young woman", "beautiful woman portrait"]),
        ("Man Portrait", "男性肖像", ["a portrait photo of a man", "handsome man portrait"]),
        ("Fashion Model", "时尚模特", ["a photo of a fashion model", "model posing in stylish clothes"]),
        ("Couple", "情侣", ["a photo of a couple together", "romantic couple portrait"]),
        ("Child", "儿童", ["a photo of a cute child", "child smiling portrait"]),
        ("Athlete", "运动人物", ["a photo of an athlete", "sporty person portrait"]),
    ],
    "动物萌宠": [
        ("Cat", "猫咪", ["a photo of a cat", "cute cat portrait"]),
        ("Dog", "狗狗", ["a photo of a dog", "cute dog portrait"]),
        ("Fox", "狐狸", ["a photo of a fox in nature", "wild fox portrait"]),
        ("Tiger", "老虎", ["a photo of a tiger", "tiger portrait"]),
        ("Lion", "狮子", ["a photo of a lion in the wild", "lion portrait"]),
        ("Bird", "鸟类", ["a photo of a colorful bird", "bird perched on a branch"]),
        ("Butterfly", "蝴蝶", ["a photo of a butterfly", "butterfly on a flower"]),
        ("Horse", "骏马", ["a photo of a horse", "horse running in a field"]),
    ],
    "花卉植物": [
        ("Roses", "玫瑰", ["a photo of red roses", "blooming roses close up"]),
        ("Tulips", "郁金香", ["a photo of tulips", "colorful tulip flowers"]),
        ("Sunflowers", "向日葵", ["a photo of sunflowers", "yellow sunflower field"]),
        ("Lavender", "薰衣草", ["a photo of lavender flowers", "purple lavender field"]),
        ("Lotus", "荷花", ["a photo of a lotus flower", "pink lotus in a pond"]),
        ("Succulents", "多肉植物", ["a photo of succulent plants", "green succulent close up"]),
        ("Green Leaves", "绿叶", ["a photo of green leaves", "tropical leaves close up"]),
    ],
    "美食甜品": [
        ("Coffee", "咖啡", ["a photo of a cup of coffee", "coffee cup close up"]),
        ("Cake", "蛋糕", ["a photo of a delicious cake", "cream cake dessert"]),
        ("Ice Cream", "冰淇淋", ["a photo of ice cream cones", "colorful ice cream"]),
        ("Fresh Fruits", "新鲜水果", ["a photo of fresh fruits", "colorful fruit platter"]),
        ("Candy", "糖果", ["a photo of colorful candies", "sweets and candy"]),
        ("Breakfast", "早餐", ["a photo of a breakfast meal", "breakfast on a table"]),
        ("Pizza", "披萨", ["a photo of a pizza", "pizza on a table"]),
    ],
    "动漫游戏": [
        ("Anime Girl", "动漫少女", ["an anime illustration of a girl", "anime character portrait of a young girl"]),
        ("Game Character", "游戏角色", ["a screenshot of a video game character", "fantasy game character art"]),
        ("Mecha Robot", "机甲", ["an illustration of a mecha robot", "sci-fi robot anime art"]),
        ("Game Scene", "游戏场景", ["a screenshot of a fantasy video game scene", "video game landscape artwork"]),
        ("Pixel Art", "像素艺术", ["a pixel art wallpaper", "retro pixel game art"]),
        ("Anime Landscape", "动漫风景", ["an anime style landscape illustration", "anime scenery artwork"]),
        ("Fantasy Warrior", "奇幻战士", ["a fantasy warrior illustration", "armored hero game art"]),
    ],
    "节日庆典": [
        ("Christmas", "圣诞节", ["a photo of a christmas tree", "christmas decorations and gifts"]),
        ("Halloween", "万圣节", ["a photo of halloween pumpkin decorations", "halloween night scene"]),
        ("Fireworks", "烟花", ["a photo of fireworks in the night sky", "colorful fireworks celebration"]),
        ("New Year", "新年", ["a photo of new year celebration lights", "festive new year decorations"]),
        ("Party", "派对", ["a photo of a party celebration", "colorful party lights"]),
        ("Lanterns", "灯笼", ["a photo of traditional lanterns", "red lanterns at a festival"]),
    ],
    "极简抽象": [
        ("Soft Gradient", "柔和渐变", ["a minimalist abstract gradient wallpaper", "soft gradient background"]),
        ("Geometric Shapes", "几何图形", ["an abstract geometric shapes wallpaper", "minimal geometric pattern"]),
        ("Liquid Art", "流体艺术", ["abstract liquid art with colorful swirls", "fluid abstract wallpaper"]),
        ("Minimal Lines", "极简线条", ["a minimal abstract lines wallpaper", "clean line pattern background"]),
        ("Surface Texture", "表面纹理", ["an abstract texture background", "minimalist surface texture"]),
        ("Flowing Waves", "流动波浪", ["an abstract colorful wave pattern", "flowing abstract waves"]),
    ],
    "汽车机车": [
        ("Sports Car", "跑车", ["a photo of a sports car", "modern supercar"]),
        ("Vintage Car", "复古汽车", ["a photo of a classic vintage car", "retro car"]),
        ("Motorcycle", "摩托车", ["a photo of a motorcycle", "sport motorcycle"]),
        ("Car on Road", "公路汽车", ["a photo of a car driving on a road", "car on a highway"]),
        ("Bicycle", "自行车", ["a photo of a bicycle", "bicycle in the city"]),
        ("Airplane", "飞机", ["a photo of an airplane", "plane flying in the sky"]),
    ],
    "其他题材": [
        ("Indoor Scene", "室内场景", ["a photo of a modern indoor room", "interior of a building"]),
        ("Object Close-up", "物品特写", ["a close up photo of an object", "detailed object photograph"]),
        ("Technology", "科技元素", ["a photo of modern technology devices", "electronic gadgets"]),
        ("Abstract Background", "抽象背景", ["an abstract background wallpaper", "colorful abstract design"]),
        ("Architecture Detail", "建筑细节", ["a photo of architectural details", "close up of a building facade"]),
        ("Miscellaneous", "其他画面", ["a generic photograph", "an ordinary picture"]),
    ],
}

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def build_text_embeds(sess, tokenizer):
    """返回归一化文本向量 [n, dim] 与每条 prompt 对应的主体索引。"""
    texts = []
    owner = []
    for style, subjects in SUBJECTS.items():
        for si, (_en, _zh, prompt_list) in enumerate(subjects):
            for p in prompt_list:
                texts.append(p + ", a wallpaper")
                owner.append((style, si))
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77)
    encs = tokenizer.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    out = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    out = out / np.linalg.norm(out, axis=-1, keepdims=True)
    return out, owner


def preprocess(path, size=224):
    """保留整幅 16:9 画面，避免中心裁切丢掉主体。"""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="D:/wallpaper-hd-site/site")
    ap.add_argument("--models", default="D:/wallpaper-hd-site/models")
    ap.add_argument("--state", default="D:/wallpaper-hd-site/state")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    site = Path(args.site)
    state = Path(args.state)
    out_path = state / "name-labels.jsonl"
    style_path = state / "style-labels.jsonl"
    print("loading models...", flush=True)
    t0 = time.time()
    so_v = ort.InferenceSession(str(Path(args.models) / "clip-vision" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    so_t = ort.InferenceSession(str(Path(args.models) / "clip-text" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(Path(args.models) / "clip-text" / "tokenizer.json"))
    print("models loaded in %.1fs" % (time.time() - t0), flush=True)
    text_emb, owner = build_text_embeds(so_t, tok)
    print("text prompts:", text_emb.shape, flush=True)

    styles = {}
    with open(style_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                styles[r["id"]] = r["style"]

    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:
                        pass
    print("already named:", len(done), flush=True)

    files = sorted((site / "thumbs").glob("*.webp"))
    if args.limit:
        files = files[:args.limit]
    todo = [f for f in files if f.stem not in done]
    print("to process:", len(todo), flush=True)

    vin = so_v.get_inputs()[0].name
    fh = open(out_path, "a", encoding="utf-8")
    processed = 0
    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        valid = []
        arrs = []
        for f in chunk:
            try:
                arrs.append(preprocess(f))
                valid.append(f)
            except Exception:
                pass
        if not arrs:
            continue
        emb = so_v.run(None, {vin: np.stack(arrs)})[0]
        emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)
        sims = emb @ text_emb.T
        for f, row in zip(valid, sims):
            style = styles.get(f.stem, "其他题材")
            candidates = [j for j, (s, _si) in enumerate(owner) if s == style]
            if not candidates:
                candidates = list(range(len(owner)))
            best = max(candidates, key=lambda j: row[j])
            s, si = owner[best]
            en, zh, _ = SUBJECTS[s][si]
            rec = {"id": f.stem, "subject_en": en, "subject_zh": zh,
                   "score": round(float(row[best]), 4)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        processed += len(valid)
        fh.flush()
        if processed % 512 < args.batch or processed == len(todo):
            el = time.time() - t0
            print("named=%d/%d rate=%.1f/s elapsed=%.0fs" %
                  (processed, len(todo), processed / el if el else 0, el), flush=True)
    fh.close()
    print("DONE total=%d elapsed=%.0fs" % (processed, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
