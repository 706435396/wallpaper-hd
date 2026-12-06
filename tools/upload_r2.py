#!/usr/bin/env python3
"""批量上传 WebP 图片到 R2，支持断点续传、并发、进度日志。
用法：
  R2_AK=.. R2_SK=.. python tools/upload_r2.py --src D:/wallpaper-hd-site/site --bucket wallpaper --workers 16
可通过 --limit N 分批跑，脚本会跳过已存在的对象。
"""
import os
import sys
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
from botocore.config import Config

ENDPOINT = "https://eef026e24c6aac5f6482f72144bbe2b9.r2.cloudflarestorage.com"
BUCKET_DEFAULT = "wallpaper"
CACHE = "public, max-age=31536000, immutable"
STATE = Path(__file__).resolve().parent.parent / "state"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--bucket", default=BUCKET_DEFAULT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="本批最多检查/上传多少个对象（0=全部）")
    ap.add_argument("--start", type=int, default=0, help="候选列表起始下标")
    ap.add_argument("--end", type=int, default=0, help="候选列表结束下标（不含）")
    ap.add_argument("--subs", default="images,thumbs", help="要上传的子目录，逗号分隔")
    ap.add_argument("--state-file", default="uploaded.jsonl")
    args = ap.parse_args()

    ak = os.environ.get("R2_AK")
    sk = os.environ.get("R2_SK")
    if not ak or not sk:
        print("ERROR: R2_AK / R2_SK not set", file=sys.stderr)
        sys.exit(1)

    s3 = boto3.client(
        "s3", endpoint_url=ENDPOINT,
        aws_access_key_id=ak, aws_secret_access_key=sk,
        config=Config(signature_version="s3v4",
                      max_pool_connections=args.workers + 4,
                      retries={"max_attempts": 5, "mode": "adaptive"}),
    )

    src = Path(args.src)
    jobs = []
    for sub in [s.strip() for s in args.subs.split(",") if s.strip()]:
        for f in sorted((src / sub).glob("*.webp")):
            jobs.append((f, sub + "/" + f.name))
    if args.start:
        jobs = jobs[args.start:]
    if args.end:
        jobs = jobs[:args.end - args.start]
    print("candidate objects in this range:", len(jobs), flush=True)

    STATE.mkdir(parents=True, exist_ok=True)
    done_path = STATE / args.state_file
    done = set()
    if done_path.exists():
        with open(done_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(line.strip())
    pending = [(f, k) for f, k in jobs if k not in done]
    if args.limit:
        pending = pending[:args.limit]
    print("pending this batch:", len(pending), flush=True)

    lock = threading.Lock()
    counter = {"ok": 0, "skip": 0, "err": 0}
    fh = open(done_path, "a", encoding="utf-8")

    def work(item):
        f, key = item
        try:
            head = s3.head_object(Bucket=args.bucket, Key=key)
            if head.get("ContentLength") == f.stat().st_size:
                return "skip", key, None
        except Exception:
            pass
        try:
            s3.upload_file(
                str(f), args.bucket, key,
                ExtraArgs={"ContentType": "image/webp", "CacheControl": CACHE},
            )
            return "ok", key, None
        except Exception as e:
            return "err", key, str(e)[:150]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, j) for j in pending]
        for i, fut in enumerate(as_completed(futures), 1):
            status, key, msg = fut.result()
            with lock:
                counter[status] += 1
                if status == "ok":
                    fh.write(key + "\n")
                if status == "err":
                    with open(STATE / "upload_failed.jsonl", "a", encoding="utf-8") as ef:
                        ef.write(key + "\t" + (msg or "") + "\n")
            if i % 1000 == 0:
                fh.flush()
                print("checked=%d ok=%d skip=%d err=%d" %
                      (i, counter["ok"], counter["skip"], counter["err"]), flush=True)
    fh.flush()
    fh.close()
    print("BATCH DONE ok=%d skip=%d err=%d" %
          (counter["ok"], counter["skip"], counter["err"]), flush=True)


if __name__ == "__main__":
    main()
