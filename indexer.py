"""
Radhe Watch Finder - indexer (runs on GitHub Actions, free).

1. Downloads the current index from the live website (so nothing is lost).
2. Reads new posts from the public Telegram channel (t.me/s/...).
3. Turns every watch photo into a "fingerprint" with the DINOv2 image model.
4. Keeps going back to older posts until the whole channel is indexed.
5. Writes the website files to ./public (the workflow publishes them).
"""

import os
import io
import re
import sys
import json
import time
import html
import hashlib
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image

CHANNEL = os.environ.get("CHANNEL", "radhereminumwatchhub")
SITE_URL = os.environ.get("SITE_URL", "").rstrip("/")       # live site, to load current index
OUT = os.environ.get("OUT_DIR", "public")
THUMBS = os.environ.get("THUMBS_DIR", "thumbs")              # small photo copies (kept in cache)
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", "40"))       # stop & publish after N minutes
MODEL_URL = "https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model_quantized.onnx"
SHARD = 1000            # post ids per shard file
PAGE_DELAY = 0.8
IST = timezone(timedelta(hours=5, minutes=30))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

T0 = time.time()
http = requests.Session()
http.headers["User-Agent"] = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def log(*a):
    print(f"[{(time.time()-T0)/60:5.1f}m]", *a, flush=True)


def time_left():
    return BUDGET_MIN * 60 - (time.time() - T0)


# ------------------------------------------------------------------ telegram
BG_RE = re.compile(r"background-image:\s*url\(['\"]?(.+?)['\"]?\)")
ID_RE = re.compile(r"/(\d+)(?:\?.*)?$")


def parse_page(page_html):
    soup = BeautifulSoup(page_html, "html.parser")
    out = []
    for msg in soup.select("div.tgme_widget_message[data-post]"):
        try:
            mid = int(msg["data-post"].split("/")[-1])
        except Exception:
            continue
        t = msg.select_one("a.tgme_widget_message_date time[datetime]") or msg.select_one("time[datetime]")
        txt = msg.select_one("div.tgme_widget_message_text")
        photos = []
        for a in msg.select("a.tgme_widget_message_photo_wrap, a.tgme_widget_message_video_player"):
            style = a.get("style", "")
            th = a.select_one("i.tgme_widget_message_video_thumb")
            if th is not None and "background-image" in th.get("style", ""):
                style = th["style"]
            m = BG_RE.search(style)
            if not m:
                continue
            mm = ID_RE.search(a.get("href") or "")
            photos.append({"pid": int(mm.group(1)) if mm else mid, "url": html.unescape(m.group(1))})
        out.append({"id": mid, "date": t["datetime"] if t else "",
                    "text": txt.get_text("\n", strip=True) if txt else "", "photos": photos})
    return out


def fetch_page(before=None):
    url = f"https://t.me/s/{CHANNEL}" + (f"?before={before}" if before else "")
    for i in range(5):
        try:
            r = http.get(url, timeout=30)
            if r.status_code == 429:
                log("rate limited, waiting"); time.sleep(30 * (i + 1)); continue
            r.raise_for_status()
            return parse_page(r.text)
        except Exception as e:
            log("page error", e); time.sleep(5 * (i + 1))
    return None


def download(url):
    for i in range(3):
        try:
            r = http.get(url, timeout=30)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            time.sleep(2 * (i + 1))
    return None


# ------------------------------------------------------------------ model
def preprocess(img):
    """Square centre crop -> 224x224 -> normalise. The web page does exactly the same."""
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((224, 224), Image.BICUBIC)
    a = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


class Model:
    def __init__(self):
        import onnxruntime as ort
        path = "model_quantized.onnx"
        if not os.path.exists(path):
            log("downloading model")
            with open(path, "wb") as f:
                f.write(requests.get(MODEL_URL, timeout=300).content)
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 2
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def embed(self, imgs):
        x = np.stack([preprocess(i) for i in imgs]).astype(np.float32)
        out = self.sess.run(None, {self.inp: x})[0]          # last_hidden_state
        v = out[:, 0, :]                                      # CLS token
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return v


def save_thumb(pid, im):
    d = f"{THUMBS}/{pid // SHARD}"
    os.makedirs(d, exist_ok=True)
    t = im.copy()
    t.thumbnail((220, 220))
    t.save(f"{d}/{pid}.jpg", "JPEG", quality=72)


def list_thumbs():
    have = set()
    for root, _, files in os.walk(THUMBS):
        for f in files:
            if f.endswith(".jpg"):
                try:
                    have.add(int(f[:-4]))
                except ValueError:
                    pass
    return have


def to_int8(v):
    m = np.abs(v).max(axis=1, keepdims=True) + 1e-8
    return np.round(v / m * 127).astype(np.int8)


# ------------------------------------------------------------------ index store
class Store:
    def __init__(self):
        self.vec = {}       # shard -> list of int8 arrays
        self.rows = {}      # shard -> list [pid, mid, url]
        self.posts = {}     # shard -> {mid: [date, text]}
        self.fail = {}      # shard -> set(pid)
        self.changed = set()
        self.seen = set()
        self.thumbs = list_thumbs()
        self.state = {"newest": 0, "oldest": None, "backfill_done": False}

    def load_remote(self):
        if not SITE_URL:
            log("no SITE_URL, starting fresh"); return
        r = http.get(f"{SITE_URL}/data/manifest.json", params={"t": time.time()}, timeout=60)
        if r.status_code == 404:
            log("no index online yet, starting fresh"); return
        r.raise_for_status()                    # any other problem: stop, never overwrite
        man = r.json()
        self.state.update(man.get("state", {}))
        for k, info in man["shards"].items():
            k = int(k)
            j = http.get(f"{SITE_URL}/data/s{k}.json", params={"h": info["h"]}, timeout=120)
            b = http.get(f"{SITE_URL}/data/s{k}.bin", params={"h": info["h"]}, timeout=120)
            j.raise_for_status(); b.raise_for_status()
            d = j.json()
            arr = np.frombuffer(b.content, np.int8).reshape(-1, 384)
            assert len(arr) == len(d["rows"]), f"shard {k} broken"
            self.vec[k] = list(arr)
            self.rows[k] = d["rows"]
            self.posts[k] = {int(a): v for a, v in d["posts"].items()}
            self.fail[k] = set(d.get("fail", []))
            self.seen.update(r_[0] for r_ in d["rows"])
            self.seen.update(self.fail[k])
        log(f"loaded {len(self.seen)} photos from live site")

    def add(self, msgs, model):
        todo = []
        for m in msgs:
            k = m["id"] // SHARD
            self.posts.setdefault(k, {})[m["id"]] = [m["date"], m["text"]]
            self.changed.add(k)
            for p in m["photos"]:
                new = p["pid"] not in self.seen
                need_thumb = p["pid"] not in self.thumbs
                if new or need_thumb:
                    todo.append((p["pid"], m["id"], p["url"], new))
                    self.seen.add(p["pid"])
        if not todo:
            return 0
        with ThreadPoolExecutor(12) as ex:
            imgs = list(ex.map(lambda t: download(t[2]), todo))
        good = []
        for t, im in zip(todo, imgs):
            if im is None:
                if t[3]:
                    self.fail.setdefault(t[0] // SHARD, set()).add(t[0])
                continue
            if t[0] not in self.thumbs:
                save_thumb(t[0], im)
                self.thumbs.add(t[0])
            if t[3]:
                good.append((t, im))
        for i in range(0, len(good), 16):
            chunk = good[i:i + 16]
            v = to_int8(model.embed([im for _, im in chunk]))
            for (t, _), row in zip(chunk, v):
                k = t[0] // SHARD
                self.vec.setdefault(k, []).append(row)
                self.rows.setdefault(k, []).append([t[0], t[1], t[2]])
                self.changed.add(k)
        return len(good)

    def missing_thumbs(self):
        return sum(1 for rows in self.rows.values() for r in rows if r[0] not in self.thumbs)

    def count(self):
        return sum(len(r) for r in self.rows.values())

    def write(self):
        os.makedirs(f"{OUT}/data", exist_ok=True)
        shards = {}
        for k in sorted(set(self.rows) | set(self.posts)):
            rows = self.rows.get(k, [])
            vec = np.array(self.vec.get(k, []), np.int8).reshape(-1, 384)
            body = json.dumps({"rows": rows, "posts": self.posts.get(k, {}),
                               "fail": sorted(self.fail.get(k, set()))}, ensure_ascii=False,
                              separators=(",", ":"))
            raw = vec.tobytes()
            with open(f"{OUT}/data/s{k}.json", "w", encoding="utf-8") as f:
                f.write(body)
            with open(f"{OUT}/data/s{k}.bin", "wb") as f:
                f.write(raw)
            h = hashlib.md5(body.encode() + raw).hexdigest()[:10]
            shards[str(k)] = {"n": len(rows), "h": h}
        man = {"channel": CHANNEL, "count": self.count(), "state": self.state,
               "updated": datetime.now(IST).strftime("%d %b %Y, %I:%M %p"), "shards": shards}
        with open(f"{OUT}/data/manifest.json", "w") as f:
            json.dump(man, f)
        log(f"wrote {self.count()} photos in {len(shards)} shards")


# ------------------------------------------------------------------ main
def main():
    st = Store()
    st.load_remote()
    model = Model()

    # 1) new posts (newest page backwards until we reach what we already have)
    before, top = None, 0
    while time_left() > 120:
        msgs = fetch_page(before)
        if not msgs:
            break
        ids = [m["id"] for m in msgs]
        top = max(top, max(ids))
        n = st.add(msgs, model)
        log(f"new posts page <= {max(ids)}: +{n} photos")
        if st.state["oldest"] is None:
            st.state["oldest"] = min(ids)
        if st.state["newest"] == 0 or min(ids) <= st.state["newest"]:
            break
        before = min(ids)
        time.sleep(PAGE_DELAY)
    st.state["newest"] = max(st.state["newest"], top)

    # 2) photo copies for already indexed posts (Telegram photo links expire)
    miss = st.missing_thumbs()
    log(f"{len(st.thumbs)} photo copies, {miss} missing")
    if miss > st.state.get("thumb_missing_after", 0) + 50:
        st.state["thumb_done"] = False
    while not st.state.get("thumb_done") and time_left() > 180:
        cur = st.state.get("thumb_cursor")
        msgs = fetch_page(cur)
        if msgs is None:
            break
        if cur:
            msgs = [m for m in msgs if m["id"] < cur]
        low = st.state["oldest"] or 0
        if not msgs or min(m["id"] for m in msgs) < low:
            msgs = [m for m in (msgs or []) if m["id"] >= low]
            st.add(msgs, model)
            st.state.update(thumb_done=True, thumb_cursor=None, thumb_missing_after=st.missing_thumbs())
            log("photo copies pass finished")
            break
        st.add(msgs, model)
        st.state["thumb_cursor"] = min(m["id"] for m in msgs)
        log(f"photo copies down to #{st.state['thumb_cursor']} ({len(st.thumbs)} copies)")
        time.sleep(PAGE_DELAY)

    # 3) older posts, until the first post of the channel
    while not st.state["backfill_done"] and time_left() > 180:
        before = st.state["oldest"]
        if not before or before <= 1:
            st.state["backfill_done"] = True; break
        msgs = fetch_page(before)
        if msgs is None:
            break
        msgs = [m for m in msgs if m["id"] < before]
        if not msgs:
            st.state["backfill_done"] = True; break
        n = st.add(msgs, model)
        st.state["oldest"] = min(m["id"] for m in msgs)
        log(f"old posts down to #{st.state['oldest']}: +{n} photos (total {st.count()})")
        time.sleep(PAGE_DELAY)

    st.write()


if __name__ == "__main__":
    main()
