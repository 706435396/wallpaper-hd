#!/usr/bin/env python3
"""构建静态壳：HTML/CSS/JS/config + data JSON，不含 images/thumbs（走 R2）。

破缓存策略：对会变的静态资源按内容哈希重命名（app.A1B2C3.js 等），
HTML / catalog 里的引用同步改写。文件名变 = 新 URL = 浏览器绕过旧缓存；
资源内容不变则文件名不变，继续吃 1 年永久缓存。
"""
from pathlib import Path
import hashlib
import json
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "site"
DIST = ROOT / "dist-shell"

if DIST.exists():
    shutil.rmtree(DIST)
DIST.mkdir(parents=True)


def hashed_copy(src: Path, subdir: str = "") -> str:
    """复制文件到 dist[/subdir]，文件名插入内容哈希，返回相对 DIST 的路径。"""
    data = src.read_bytes()
    h = hashlib.md5(data).hexdigest()[:8].upper()
    name = src.stem + "." + h + src.suffix
    target_dir = DIST / subdir if subdir else DIST
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / name).write_bytes(data)
    return (subdir + "/" + name) if subdir else name


# 1) 主资源：带哈希文件名
new_names = {}
for name in ("styles.css", "config.js", "app.js"):
    p = SRC / name
    if p.exists():
        new_names[name] = hashed_copy(p)

# 2) data 目录：i18n.js 与所有 batch JSON 带哈希，catalog.json 保持固定名（入口）
(DIST / "data").mkdir()
new_names["data/i18n.js"] = hashed_copy(SRC / "data" / "i18n.js", "data")

batch_map = {}  # 原文件名 -> 新文件名
for p in sorted((SRC / "data").glob("batch-*.json")) + sorted((SRC / "data").glob("v-batch-*.json")):
    new = hashed_copy(p, "data")
    batch_map[p.name] = new.split("/")[-1]


def hashed_catalog(name):
    """改写 batches[].file 为哈希名，再对 catalog 本身内容哈希。"""
    src = SRC / "data" / name
    if not src.exists():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))
    for b in data.get("batches", []):
        if b["file"] in batch_map:
            b["file"] = batch_map[b["file"]]
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    h = hashlib.md5(raw).hexdigest()[:8].upper()
    out_name = src.stem + "." + h + ".json"
    (DIST / "data" / out_name).write_bytes(raw)
    return "data/" + out_name


cat_name = hashed_catalog("catalog.json")
vcat_name = hashed_catalog("catalog-vertical.json")

# 3) index.html：改写资源引用，并注入 catalog 真实路径
html = (SRC / "index.html").read_text(encoding="utf-8")
html = html.replace('href="styles.css"', 'href="%s"' % new_names["styles.css"])
html = html.replace('src="config.js"', 'src="%s"' % new_names["config.js"])
html = html.replace('src="data/i18n.js"', 'src="%s"' % new_names["data/i18n.js"])
html = html.replace('src="app.js"', 'src="%s"' % new_names["app.js"])
inject = '<script>window.CATALOG_FILE = "%s";\n  ' % cat_name
if vcat_name:
    inject += 'window.CATALOG_VERTICAL_FILE = "%s";\n  ' % vcat_name
inject += '</script>\n  '
html = html.replace('<script src="%s"></script>' % new_names["app.js"],
                    inject + '<script src="%s"></script>' % new_names["app.js"])
(DIST / "index.html").write_text(html, encoding="utf-8")

# 4) 缓存头：HTML/config/catalog 短缓存可校验；哈希资源永久缓存
headers = DIST / "_headers"
# 注意：CF Pages 规则按文件顺序应用，重复 header 会逗号拼接。
# 因此通用安全头/缓存头在前，需要不同缓存策略的精确规则在后，用 ! 先 detach 再重设。
headers.write_text(
    "/*\n"
    "  X-Content-Type-Options: nosniff\n"
    "  X-Frame-Options: DENY\n"
    "  Referrer-Policy: strict-origin-when-cross-origin\n"
    "  Cache-Control: public, max-age=31536000, immutable\n"
    "\n"
    "/index.html\n"
    "  ! Cache-Control\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n"
    "\n"
    "/\n"
    "  ! Cache-Control\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n"
    "\n"
    "/config.js\n"
    "  ! Cache-Control\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n"
    "\n"
    "/data/catalog.json\n"
    "  ! Cache-Control\n"
    "  Cache-Control: public, max-age=0, must-revalidate\n",
    encoding="utf-8",
)

files = [p for p in DIST.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
print("shell files:", len(files), "size: %.2f MB" % (size / 1024 / 1024))
print("hashed:", ", ".join(sorted(new_names.values())))
print("batches hashed:", len(batch_map))
