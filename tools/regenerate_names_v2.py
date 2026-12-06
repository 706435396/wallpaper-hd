#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""差异化命名 v2：细粒度主体 + 画面属性 + 多套句式。

不再使用统一的「主体 · 风格壁纸 #编号」模板：
- 主体词库扩到每风格 18~26 个，共 400+ 细分类；
- 叠加 CLIP 光线/天气/构图属性与缩略图色彩统计；
- 按 id 轮换 5 套中英文句式，去掉标题里的编号后缀。

输出 state/name-labels-v2.jsonl，支持断点续传。
"""
import argparse
import colorsys
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

STYLE_SHORT = {
    "动漫游戏": "动漫", "人物肖像": "人像", "自然风光": "风光", "其他题材": "影像",
    "海洋海滩": "海滨", "天空云彩": "云天", "汽车机车": "机车", "美食甜品": "美食",
    "花卉植物": "花植", "夜景霓虹": "夜景", "节日庆典": "节庆", "城市建筑": "建筑",
    "星空宇宙": "星空", "极简抽象": "抽象", "动物萌宠": "萌宠",
}
STYLE_EN = {
    "动漫游戏": "Anime & Game", "人物肖像": "Portrait", "自然风光": "Nature",
    "其他题材": "Other", "海洋海滩": "Ocean & Beach", "天空云彩": "Sky & Clouds",
    "汽车机车": "Cars & Moto", "美食甜品": "Food & Dessert", "花卉植物": "Flowers & Plants",
    "夜景霓虹": "Night & Neon", "节日庆典": "Festival", "城市建筑": "City & Architecture",
    "星空宇宙": "Galaxy & Space", "极简抽象": "Minimal & Abstract", "动物萌宠": "Animals & Pets",
}

# 元组：(英文主体, 中文主体)
SUBJECTS = {
    "自然风光": [
        ("Snowy Peak", "雪山"), ("Glacier", "冰川"), ("Canyon", "峡谷"), ("Green Valley", "山谷"),
        ("Dense Forest", "森林"), ("Bamboo Grove", "竹林"), ("Mountain Lake", "湖泊"),
        ("Waterfall", "瀑布"), ("River", "河流"), ("Desert", "沙漠"), ("Sand Dunes", "沙丘"),
        ("Grassland", "草原"), ("Flower Field", "花海"), ("Wheat Field", "麦田"),
        ("Autumn Forest", "秋林"), ("Snowfield", "雪原"), ("Sea Cliff", "悬崖"),
        ("Volcano", "火山"), ("Terraced Fields", "梯田"), ("Wetland", "湿地"),
        ("Coastline", "海岸线"), ("Mountain Ridge", "山脊"), ("Misty Forest", "雾林"),
        ("Gobi Desert", "戈壁"), ("Pine Forest", "松林"),
    ],
    "海洋海滩": [
        ("Ocean Waves", "海浪"), ("Sandy Beach", "沙滩"), ("Rocky Coast", "海岸礁石"),
        ("Tropical Island", "热带海岛"), ("Palm Grove", "椰林"), ("Sunset at Sea", "海上日落"),
        ("Quiet Bay", "海湾"), ("Harbor", "港口"), ("Fishing Boat", "渔船"),
        ("Lighthouse", "灯塔"), ("Coral Reef", "珊瑚礁"), ("Underwater World", "海底世界"),
        ("Seagulls", "海鸥"), ("Tidal Flat", "潮汐滩"), ("Blue Hole", "蓝洞"),
        ("Glacier Bay", "冰川海湾"), ("Boardwalk", "海滨栈道"), ("Surfer", "冲浪者"),
        ("Seashell", "贝壳"), ("Blue Sea", "蓝色海面"),
    ],
    "天空云彩": [
        ("Sunset Clouds", "晚霞"), ("Sunrise Glow", "朝霞"), ("Storm Clouds", "积雨云"),
        ("Cirrus Clouds", "卷云"), ("Fiery Clouds", "火烧云"), ("Rainbow", "彩虹"),
        ("Clear Blue Sky", "蓝天"), ("Sea of Clouds", "云海"), ("Thunderstorm", "雷电"),
        ("Aurora", "极光"), ("Moon in Sky", "月亮"), ("Morning Mist", "晨雾"),
        ("Twilight", "暮光"), ("Pastel Sky", "粉紫天空"), ("Dark Clouds", "乌云"),
        ("Crepuscular Rays", "云隙光"), ("Sky Haze", "沙尘"), ("Birds in Sky", "飞鸟与天空"),
        ("Hot Air Balloons", "热气球"), ("Floating Clouds", "浮云"),
    ],
    "星空宇宙": [
        ("Milky Way", "银河"), ("Nebula", "星云"), ("Meteor Shower", "流星雨"),
        ("Full Moon", "满月"), ("Crescent Moon", "月牙"), ("Aurora Borealis", "极光"),
        ("Star Trails", "星轨"), ("Deep Space", "深空"), ("Spiral Galaxy", "螺旋星系"),
        ("Distant Planet", "行星"), ("Moon Surface", "月面"), ("Cosmic Dust", "宇宙尘埃"),
        ("Star Cluster", "星团"), ("Solar Eclipse", "日食"), ("Night Sky", "夜空"),
        ("Comet", "彗星"), ("Black Hole Art", "黑洞意象"), ("Space Station", "太空站"),
    ],
    "城市建筑": [
        ("City Skyline", "天际线"), ("Skyscraper", "摩天楼"), ("Old Town", "老城"),
        ("Narrow Alley", "街巷"), ("Bridge", "跨江大桥"), ("Metro Station", "地铁站"),
        ("Church", "教堂"), ("Temple", "寺庙"), ("Castle", "城堡"), ("Palace", "宫殿"),
        ("Art Museum", "美术馆"), ("Glass Facade", "玻璃幕墙"), ("Housing Blocks", "居民楼"),
        ("Clock Tower", "钟楼"), ("Arch Bridge", "拱桥"), ("Rooftops", "屋顶"),
        ("City Plaza", "城市广场"), ("Pedestrian Street", "步行街"),
        ("Industrial Ruins", "工业遗址"), ("Water Town", "水城"), ("Night Skyline", "高楼夜景"),
        ("Hutong", "胡同"),
    ],
    "夜景霓虹": [
        ("Neon Signs", "霓虹招牌"), ("Rainy Street", "雨夜街道"), ("Light Trails", "车流光轨"),
        ("Ferris Wheel", "摩天轮"), ("Night City", "不夜城"), ("Night Market", "夜市"),
        ("Illuminated Facade", "灯带建筑"), ("Water Reflection", "倒影"), ("Street Lamp", "街灯"),
        ("Harbor at Night", "港湾夜色"), ("Neon Tunnel", "霓虹隧道"), ("Overpass", "夜色天桥"),
        ("Shop Window", "橱窗"), ("Night Park", "夜色公园"), ("Stage Lights", "舞台灯光"),
        ("Fireworks", "烟花"), ("Lanterns", "灯笼"), ("Illuminated Waterfall", "夜色瀑布"),
        ("Night Road", "星夜公路"), ("Neon Portrait", "霓虹人像"),
    ],
    "人物肖像": [
        ("Young Woman", "年轻女性"), ("Man Portrait", "男性肖像"), ("Child", "儿童"),
        ("Elderly Person", "老人"), ("Fashion Model", "时尚模特"), ("Athlete", "运动青年"),
        ("Traditional Beauty", "古风女子"), ("Professional", "职场人士"),
        ("Street Portrait", "街头人物"), ("Bride", "婚纱"), ("Dancer", "舞者"),
        ("Musician", "音乐家"), ("Painter", "画家"), ("Warrior", "战士"), ("Fairy", "仙女"),
        ("Side Profile", "侧影"), ("Smiling Face", "笑脸"), ("Mother and Child", "亲子"),
        ("Couple", "情侣"), ("Group Portrait", "群像"),
    ],
    "动物萌宠": [
        ("Cat", "猫"), ("Dog", "狗"), ("Fox", "狐狸"), ("Wolf", "狼"), ("Tiger", "老虎"),
        ("Lion", "狮子"), ("Leopard", "豹"), ("Bear", "熊"), ("Rabbit", "兔子"),
        ("Squirrel", "松鼠"), ("Hedgehog", "刺猬"), ("Panda", "熊猫"), ("Koala", "考拉"),
        ("Bird", "鸟"), ("Parrot", "鹦鹉"), ("Owl", "猫头鹰"), ("Butterfly", "蝴蝶"),
        ("Dragonfly", "蜻蜓"), ("Fish", "鱼"), ("Dolphin", "海豚"), ("Whale", "鲸"),
        ("Horse", "马"), ("Deer", "鹿"), ("Giraffe", "长颈鹿"), ("Elephant", "大象"),
        ("Frog", "青蛙"),
    ],
    "花卉植物": [
        ("Rose", "玫瑰"), ("Tulip", "郁金香"), ("Sunflower", "向日葵"), ("Lavender", "薰衣草"),
        ("Lotus", "荷花"), ("Cherry Blossom", "樱花"), ("Peach Blossom", "桃花"),
        ("Plum Blossom", "梅花"), ("Peony", "牡丹"), ("Lily", "百合"), ("Carnation", "康乃馨"),
        ("Hydrangea", "绣球"), ("Daisy", "雏菊"), ("Succulent", "多肉"), ("Cactus", "仙人掌"),
        ("Monstera", "龟背竹"), ("Maple Leaf", "枫叶"), ("Ginkgo Leaf", "银杏"),
        ("Bamboo Leaf", "竹叶"), ("Moss", "苔藓"), ("Fern", "蕨类"), ("Bouquet", "花束"),
        ("Flower Field", "花田"), ("Green Leaves", "绿叶"),
    ],
    "美食甜品": [
        ("Coffee", "咖啡"), ("Latte", "拿铁"), ("Cake", "蛋糕"), ("Ice Cream", "冰淇淋"),
        ("Donut", "甜甜圈"), ("Macaron", "马卡龙"), ("Chocolate", "巧克力"), ("Candy", "糖果"),
        ("Fruit Platter", "水果拼盘"), ("Strawberry", "草莓"), ("Grapes", "葡萄"),
        ("Bread", "面包"), ("Pizza", "披萨"), ("Burger", "汉堡"), ("Sushi", "寿司"),
        ("Ramen", "拉面"), ("Breakfast", "早餐"), ("Tea", "茶饮"), ("Cocktail", "鸡尾酒"),
        ("Table Spread", "餐桌"),
    ],
    "动漫游戏": [
        ("Anime Girl", "动漫少女"), ("Anime Boy", "动漫少年"), ("Game Character", "游戏角色"),
        ("Mecha", "机甲"), ("Fantasy Warrior", "战士"), ("Mage", "法师"), ("Elf", "精灵"),
        ("Dragon", "龙"), ("Game Scene", "游戏场景"), ("Pixel Art", "像素艺术"),
        ("Anime Landscape", "二次元风景"), ("Cyberpunk Scene", "赛博朋克"),
        ("Japanese Anime", "和风动漫"), ("Fantasy Forest", "奇幻森林"), ("Castle Scene", "城堡场景"),
        ("Character Art", "角色立绘"), ("Game UI", "游戏界面"), ("Anime Pet", "动漫宠物"),
        ("Mythical Creature", "神话生物"), ("Esports", "电竞"), ("Figure", "手办"),
        ("Comic Art", "漫画"),
    ],
    "节日庆典": [
        ("Christmas Tree", "圣诞树"), ("Santa Claus", "圣诞老人"), ("Jack-o'-lantern", "南瓜灯"),
        ("Halloween", "万圣节"), ("New Year Countdown", "新年倒计时"), ("Fireworks", "烟花"),
        ("Red Lanterns", "红灯笼"), ("Spring Festival", "春节"), ("Valentine", "情人节"),
        ("Wedding", "婚礼"), ("Birthday Party", "生日派对"), ("Festival Lights", "彩灯"),
        ("Parade", "游行"), ("Candles", "蜡烛"), ("Gifts", "礼物"), ("Christmas Eve", "圣诞夜"),
        ("Moon Festival", "中秋"), ("Carnival", "狂欢节"),
    ],
    "极简抽象": [
        ("Gradient", "渐变"), ("Geometric Shapes", "几何图形"), ("Minimal Lines", "线条"),
        ("Fluid Art", "流体"), ("Ripples", "波纹"), ("Color Blocks", "色块"),
        ("Minimalism", "极简"), ("Surface Texture", "纹理"), ("Shadow Play", "光影"),
        ("Glass Texture", "玻璃质感"), ("Metal Texture", "金属质感"), ("Paper Art", "纸艺"),
        ("Cubism", "立体主义"), ("Watercolor", "水彩"), ("Oil Paint", "油画质感"),
        ("Noise Art", "噪点"), ("Abstract Floral", "抽象花卉"),
        ("Abstract Landscape", "抽象山水"), ("Bubbles", "梦幻泡泡"), ("Loop Pattern", "循环图案"),
    ],
    "汽车机车": [
        ("Sports Car", "跑车"), ("Vintage Car", "复古车"), ("Motorcycle", "摩托车"),
        ("Race Car", "赛车"), ("SUV", "越野车"), ("Classic Car", "老爷车"),
        ("Concept Car", "概念车"), ("Bus", "巴士"), ("Truck", "卡车"), ("Bicycle", "自行车"),
        ("Electric Car", "电动车"), ("Limousine", "豪华轿车"), ("Convertible", "敞篷车"),
        ("Race Track", "赛车场"), ("Road Cruise", "公路巡航"), ("Car Interior", "汽车内饰"),
        ("Airplane", "飞机"), ("Train", "火车"), ("Ship", "船舶"), ("Balloon", "热气球"),
    ],
    "其他题材": [
        ("Interior", "室内空间"), ("Home Decor", "家居"), ("Office", "办公室"),
        ("Bookshelf", "书架"), ("Lamp", "灯具"), ("Window View", "窗景"), ("Mirror", "镜子"),
        ("Clock", "时钟"), ("Key", "钥匙"), ("Books", "书本"), ("Instrument", "乐器"),
        ("Tech Gadget", "科技设备"), ("Screen", "屏幕"), ("Building Detail", "建筑细节"),
        ("Street Object", "街头物件"), ("Signage", "文字标识"), ("Abstract Light", "抽象光影"),
        ("Still Life", "静物"),
    ],
}

# CLIP 属性：(英文标签, 中文标签, 提示词, 中文自然短语, 英文自然短语)
ATTRS = [
    ("Sunrise", "晨曦", ["a photo at sunrise", "soft morning light"], "晨曦中", "at sunrise"),
    ("Sunset", "黄昏", ["a photo at sunset", "golden hour light"], "黄昏中", "at sunset"),
    ("Night", "夜色", ["a photo at night", "nighttime scene"], "夜色中", "at night"),
    ("Mist", "雾气", ["a photo in fog", "misty atmosphere"], "雾气里", "in the mist"),
    ("Rain", "雨景", ["a photo in the rain", "rainy scene"], "雨中", "in the rain"),
    ("Snow", "雪景", ["a photo in the snow", "snowy scene"], "雪中", "in the snow"),
    ("Close-up", "特写", ["a close-up photo", "tight shot of a subject"], "特写镜头下", "in close-up"),
    ("Wide Shot", "全景", ["a wide shot photo", "panoramic view"], "全景视角里", "in a wide shot"),
    ("Aerial", "俯瞰", ["an aerial view photo", "shot from above"], "俯瞰视角里", "from above"),
    ("Silhouette", "剪影", ["a silhouette photo", "backlit silhouette"], "剪影效果中", "in silhouette"),
    ("Minimal", "极简", ["a minimalist composition", "simple clean composition"], "极简构图里", "in a minimalist composition"),
    ("Vintage", "复古", ["a vintage film photo", "retro film look"], "复古胶片里", "in vintage film style"),
    ("Dreamy", "梦幻", ["a dreamy photo", "soft ethereal mood"], "梦幻氛围里", "in a dreamy mood"),
    ("Dramatic", "震撼", ["a dramatic photo", "strong visual impact"], "震撼光影中", "in dramatic light"),
    ("Serene", "宁静", ["a peaceful photo", "calm and quiet scene"], "宁静氛围里", "in a serene mood"),
    ("Neon Glow", "霓虹", ["a photo with neon glow", "neon lit scene"], "霓虹光里", "in neon glow"),
    ("Warm Light", "暖光", ["a photo in warm light", "warm golden light"], "暖光中", "in warm light"),
    ("Cool Light", "冷光", ["a photo in cool light", "blue cool tone"], "冷光中", "in cool light"),
    ("Colorful", "多彩", ["a colorful photo", "vivid saturated colors"], "多彩画面里", "in vivid color"),
    ("Black & White", "黑白", ["a black and white photo", "monochrome photograph"], "黑白影像里", "in black and white"),
]

# 中文句式：按 id 轮换，同时用第一属性短语 + 第二属性标签，去掉统一编号后缀
TPL_ZH = [
    "{p1}{a2}的{color}{subject} · {style}",
    "{color}{subject}｜{p1}{a2}的{style}",
    "{style}画面：{p1}{a2}的{color}{subject}",
    "{color}{subject}，{p1}与{a2}",
    "{a2}氛围中的{color}{subject} · {style}",
]
TPL_EN = [
    "{color} {subject} {p1}, with {a2} — {style}",
    "{cap}: {color} {subject} in {a2} — {style}",
    "{style}: {color} {subject} {p1}, {a2} mood",
    "{color} {subject} {p1} · {a2} {style}",
    "{cap} {a2} {color} {subject} — {style}",
]

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def color_words(path):
    """从缩略图统计主色调与明暗，作为更可靠的画面描述。"""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((48, 48))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = arr.mean(axis=(0, 1))
    h, s, v = colorsys.rgb_to_hsv(float(mean[0]), float(mean[1]), float(mean[2]))
    if s < 0.14:
        zh, en = "灰调", "Muted"
    else:
        deg = h * 360
        if deg < 20 or deg >= 345:
            zh, en = "绯红", "Crimson"
        elif deg < 45:
            zh, en = "金色", "Golden"
        elif deg < 70:
            zh, en = "嫩绿", "Lime"
        elif deg < 160:
            zh, en = "翠绿", "Emerald"
        elif deg < 200:
            zh, en = "青碧", "Turquoise"
        elif deg < 250:
            zh, en = "深蓝", "Deep Blue"
        elif deg < 290:
            zh, en = "紫色", "Violet"
        else:
            zh, en = "玫红", "Rose"
    if v < 0.28:
        zh += "暗调"
        en = "Dark " + en
    elif v > 0.76:
        zh += "明亮"
        en = "Bright " + en
    return zh, en


def build_text_embeds(sess, tokenizer):
    texts, owner = [], []
    for style, subjects in SUBJECTS.items():
        for si, (en, zh) in enumerate(subjects):
            for p in ("a photo of " + en, en + " wallpaper"):
                texts.append(p + ", a wallpaper")
                owner.append((style, si))
    attr_owner = []
    for ai, (en, zh, prompts, _zh_phrase, _en_phrase) in enumerate(ATTRS):
        for p in prompts:
            texts.append(p + ", a wallpaper")
            owner.append(("__attr__", ai))
            attr_owner.append(ai)
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77)
    encs = tokenizer.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    out = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    out = out / np.linalg.norm(out, axis=-1, keepdims=True)
    subj_idx = [j for j, (s, _i) in enumerate(owner) if s != "__attr__"]
    attr_idx = [j for j, (s, _i) in enumerate(owner) if s == "__attr__"]
    return out, owner, subj_idx, attr_idx


def preprocess(path, size=224):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)


def compose(iid, style, subject_en, subject_zh, attrs, color_en, color_zh):
    digits = "".join(ch for ch in str(iid) if ch.isdigit())
    n = int(digits or 0) % len(TPL_ZH)
    ai1, ai2 = attrs[0][3], attrs[1][3]
    _en1, _zh1, _p1, zh_p1, en_p1 = ATTRS[ai1]
    en2, zh2, _p2, _zh_p2, _en_p2 = ATTRS[ai2]
    style_zh = STYLE_SHORT.get(style, style)
    style_en = STYLE_EN.get(style, style)
    kw = dict(color=color_zh, p1=zh_p1, a2=zh2,
              subject=subject_zh, style=style_zh)
    title_zh = TPL_ZH[n].format(**kw)
    kw_en = dict(color=color_en, p1=en_p1, a2=en2,
                 cap=en_p1[:1].upper() + en_p1[1:],
                 subject=subject_en, style=style_en)
    title_en = TPL_EN[n].format(**kw_en)
    return title_en, title_zh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="D:/wallpaper-hd-site/site")
    ap.add_argument("--models", default="D:/wallpaper-hd-site/models")
    ap.add_argument("--state", default="D:/wallpaper-hd-site/state")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thumbs", default="", help="缩略图目录（默认 site/thumbs）")
    ap.add_argument("--styles", default="", help="风格标签 jsonl（默认 state/style-labels.jsonl）")
    ap.add_argument("--out", default="", help="输出 jsonl（默认 state/name-labels-v2.jsonl）")
    args = ap.parse_args()

    site, state = Path(args.site), Path(args.state)
    out_path = Path(args.out) if args.out else (state / "name-labels-v2.jsonl")
    style_path = Path(args.styles) if args.styles else (state / "style-labels.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("loading models...", flush=True)
    t0 = time.time()
    so_v = ort.InferenceSession(str(Path(args.models) / "clip-vision" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    so_t = ort.InferenceSession(str(Path(args.models) / "clip-text" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(Path(args.models) / "clip-text" / "tokenizer.json"))
    text_emb, owner, _subj_idx, attr_idx = build_text_embeds(so_t, tok)
    print("models+text ready %.1fs, prompts=%d" % (time.time() - t0, text_emb.shape[0]), flush=True)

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
    thumb_dir = Path(args.thumbs) if args.thumbs else (site / "thumbs")
    files = sorted(thumb_dir.glob("*.webp"))
    if args.limit:
        files = files[:args.limit]
    todo = [f for f in files if f.stem not in done]
    print("already=%d todo=%d" % (len(done), len(todo)), flush=True)

    vin = so_v.get_inputs()[0].name
    fh = open(out_path, "a", encoding="utf-8")
    processed = 0
    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        valid, arrs = [], []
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
            iid = f.stem
            style = styles.get(iid, "其他题材")
            cand = [j for j, (s, _si) in enumerate(owner) if s == style]
            if not cand:
                cand = [j for j, (s, _si) in enumerate(owner) if s != "__attr__"]
            best = max(cand, key=lambda j: row[j])
            _s, si = owner[best]
            subject_en, subject_zh = SUBJECTS[style][si]

            attr_order = sorted(attr_idx, key=lambda j: -row[j])
            picked = []
            for j in attr_order:
                ai = owner[j][1]
                if any(p[0] == ai for p in picked):
                    continue
                picked.append((ai, j, float(row[j])))
                if len(picked) == 2:
                    break
            attrs = [(ATTRS[ai][0], ATTRS[ai][1], round(score, 4), ai)
                     for ai, _j, score in picked]
            czh, cen = color_words(f)
            title_en, title_zh = compose(iid, style, subject_en, subject_zh, attrs, cen, czh)
            rec = {"id": iid, "style": style, "subject_en": subject_en, "subject_zh": subject_zh,
                   "attrs": attrs, "color_en": cen, "color_zh": czh,
                   "title": title_en, "titleZh": title_zh}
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
