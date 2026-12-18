# -*- coding: utf-8 -*-
"""用系统真实运行截图合成 1 分钟项目演示视频（1600x900, 30fps）。

全部素材均来自 headless 浏览器对本地服务的真实截屏，不含桌面其它窗口。
为避免长页面整体缩放后文字过小，每个镜头都对页面做区域裁剪后再放大呈现。
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOT = os.path.join(ROOT, "04_演示")
OUT = os.path.join(SHOT, "DEMO_系统运行演示.mp4")

W, H = 1600, 900
S = W / 1280.0          # 相对 1280x720 设计稿的缩放系数
FPS = 30
FADE = 8                # 段间交叉淡化帧数
BG = (7, 11, 23)
CYAN = (34, 211, 238)
INK = (232, 246, 251)
SUB = (150, 172, 192)

FONT_BD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_RG = r"C:\Windows\Fonts\msyh.ttc"

MAX_W = W - int(160 * S)
MAX_H = H - int(200 * S)


def font(path, size):
    return ImageFont.truetype(path, max(10, int(size * S)))


def background():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    step = int(40 * S)
    for x in range(0, W, step):
        d.line([(x, 0), (x, H)], fill=(12, 18, 33), width=1)
    for y in range(0, H, step):
        d.line([(0, y), (W, y)], fill=(12, 18, 33), width=1)
    return img


BASE = background()
_CACHE: dict[str, Image.Image] = {}


def shot(name: str) -> Image.Image:
    if name not in _CACHE:
        _CACHE[name] = Image.open(os.path.join(SHOT, name)).convert("RGB")
    return _CACHE[name]


def region(name: str, box) -> Image.Image:
    return shot(name).crop(box)


def fit(img: Image.Image, zoom: float = 1.0) -> Image.Image:
    w, h = img.size
    scale = min(MAX_W / w, MAX_H / h) * zoom
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    if nw > MAX_W or nh > MAX_H:
        left = max(0, (nw - MAX_W) // 2)
        top = max(0, (nh - MAX_H) // 2)
        img = img.crop((left, top, left + min(nw, MAX_W), top + min(nh, MAX_H)))
    return img


def paste_center(canvas, img):
    x = (W - img.size[0]) // 2
    y = int((H - 70 * S - img.size[1]) / 2)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x - 2, y - 2, x + img.size[0] + 1, y + img.size[1] + 1],
                        radius=int(10 * S), outline=(30, 45, 70), width=1)
    canvas.paste(img, (x, y))


def wrap(d, text, f, max_w):
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=f) > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def draw_caption(canvas, text):
    if not text:
        return
    f = font(FONT_BD, 21)
    d = ImageDraw.Draw(canvas)
    lines = wrap(d, text, f, W - int(200 * S))
    line_h = int(32 * S)
    pad = int(13 * S)
    box_h = line_h * len(lines) + pad * 2
    bottom = int(26 * S)
    x0, y0 = int(60 * S), H - box_h - bottom
    x1, y1 = W - int(60 * S), H - bottom
    d.rounded_rectangle([x0, y0, x1, y1], radius=int(14 * S), fill=(4, 8, 18),
                        outline=CYAN, width=1)
    for i, ln in enumerate(lines):
        tw = d.textlength(ln, font=f)
        d.text(((W - tw) / 2, y0 + pad + i * line_h), ln, font=f, fill=INK)


def text_card(title, subtitle=None, footer=None):
    canvas = BASE.copy()
    d = ImageDraw.Draw(canvas)
    ft, fs, ff = font(FONT_BD, 46), font(FONT_RG, 22), font(FONT_RG, 18)
    tw = d.textlength(title, font=ft)
    d.text(((W - tw) / 2, 270 * S), title, font=ft, fill=INK)
    d.line([(W / 2 - 120 * S, 340 * S), (W / 2 + 120 * S, 340 * S)], fill=CYAN, width=2)
    if subtitle:
        sw = d.textlength(subtitle, font=fs)
        d.text(((W - sw) / 2, 372 * S), subtitle, font=fs, fill=(198, 218, 234))
    if footer:
        fw = d.textlength(footer, font=ff)
        d.text(((W - fw) / 2, 470 * S), footer, font=ff, fill=SUB)
    return canvas


def stats_card():
    canvas = BASE.copy()
    d = ImageDraw.Draw(canvas)
    f_title = font(FONT_BD, 30)
    f_head = font(FONT_BD, 19)
    f_cell = font(FONT_RG, 21)

    title = "MetaQA 测试集 · 每档 500 题 · 零训练"
    d.text(((W - d.textlength(title, font=f_title)) / 2, 92 * S), title,
           font=f_title, fill=INK)

    cols = ["", "1-hop", "2-hop", "3-hop"]
    rows = [("H@1", "0.952", "0.902", "0.584"),
            ("H@3", "0.982", "0.926", "0.748"),
            ("H@10", "0.988", "0.934", "0.784"),
            ("MRR", "0.967", "0.914", "0.666")]
    x0, y0 = 265 * S, 176 * S
    col_w = [150 * S, 200 * S, 200 * S, 200 * S]
    x = x0
    for i, c in enumerate(cols):
        if c:
            tw = d.textlength(c, font=f_head)
            d.text((x + (col_w[i] - tw) / 2, y0), c, font=f_head, fill=CYAN)
        x += col_w[i]
    d.line([(x0, y0 + 40 * S), (x0 + sum(col_w), y0 + 40 * S)],
           fill=(40, 60, 90), width=1)

    for r, row in enumerate(rows):
        y = y0 + (56 + r * 60) * S
        x = x0
        for i, cell in enumerate(row):
            f = f_head if i == 0 else f_cell
            color = (198, 218, 234) if i == 0 else INK
            tw = d.textlength(cell, font=f)
            d.text((x + (col_w[i] - tw) / 2, y), cell, font=f, fill=color)
            x += col_w[i]

    notes = [
        "消融：去掉语义引导后 2-hop 由 0.902 降到 0.452，是最关键组件",
        "拒答：300 条虚构实体问题全部拒答，拒答率 1.000",
        "效率：单题平均 6.61 ms，P95 11.05 ms，单核约 151 QPS",
    ]
    fn = font(FONT_RG, 19)
    for i, t in enumerate(notes):
        cy = (492 + i * 42) * S
        d.ellipse([x0 - 6 * S, cy - 1, x0 + 2 * S, cy + 7], fill=CYAN)
        d.text((x0 + 18 * S, cy - 9), t, font=fn, fill=(198, 218, 234))
    return canvas


# ---- 页面区域坐标（基于 1500px 宽的整页长截图，均已按实际内容边界校准）----
TOP1 = ("shot_full1.png", (0, 0, 1500, 352))
ANS1 = ("shot_full1.png", (66, 344, 766, 694))
SKL1 = ("shot_full1.png", (770, 344, 1424, 694))
EVD1 = ("shot_full1.png", (58, 728, 1430, 1292))

TOP2 = ("shot_full2.png", (0, 0, 1500, 362))
ANS2 = ("shot_full2.png", (66, 344, 766, 714))
SKL2 = ("shot_full2.png", (770, 344, 1428, 714))
EVD2 = ("shot_full2.png", (58, 740, 1430, 1380))

HOME = ("shot_home.png", (0, 0, 1500, 470))
TAGS = ("shot3_crop.png", (23, 0, 1465, 760))
REFU = ("shot4_crop.png", (23, 21, 1465, 559))


def render_segment(kind, payload, cap, zoom, dur, first):
    n = int(dur * FPS) + (0 if first else FADE)
    out = []
    for i in range(n):
        t = i / max(1, n - 1)
        canvas = BASE.copy()
        if kind == "card":
            canvas = text_card(*payload)
        elif kind == "stats":
            canvas = stats_card()
        else:
            name, box = payload
            z = 1.0 + (zoom - 1.0) * t
            paste_center(canvas, fit(region(name, box), z))
        draw_caption(canvas, cap)
        out.append(np.array(canvas, dtype=np.uint8))
    return out


SEGS = [
    ("card", ("KGPathSearch", "面向知识图谱多跳问答的语义引导混合路径搜索",
              "《人工智能》期末课程论文 · 郑彦翔 · 202425310726"), None, 1.0, 3.6),
    ("shot", HOME, "① 零依赖后端：134,741 三元组 · 43,234 实体 · 9 种关系", 1.02, 3.4),
    ("shot", TOP1, "② 输入一道两跳问题，主题实体用方括号标注", 1.02, 4.2),
    ("shot", ANS1, "③ 答案排序：Luke Greenfield 6.396，前五位全是导演", 1.10, 4.6),
    ("shot", SKL1, "④ 候选骨架由 MCTS + GA 搜索，末跳方向决定答案类型", 1.10, 4.4),
    ("shot", EVD1, "⑤ 每个答案都能追溯到真实三元组路径：演员 → 电影 → 导演", 1.04, 5.2),
    ("shot", TOP2, "⑥ 换成三跳：共同导演的影片分别用什么语言", 1.02, 4.2),
    ("shot", ANS2, "⑦ 三跳答案 Mende / Polish / Japanese", 1.10, 3.8),
    ("shot", SKL2, "⑧ 骨架含一次反向边 −directed_by，与问句的共同导演语义一致", 1.10, 3.6),
    ("shot", EVD2, "⑨ 六条证据链逐层展开到语言节点", 1.04, 4.4),
    ("shot", TAGS, "⑩ 换一类关系：查理·考夫曼编剧作品的标签", 1.03, 4.0),
    ("shot", REFU, "⑪ 实体不在图谱中 → 主动拒答，不生成无依据答案", 1.04, 4.0),
    ("stats", None, None, 1.0, 4.6),
    ("card", ("谢谢观看", "让每一个结论都可追溯到具体的三元组",
              "github.com/123133414/kgpathsearch"), None, 1.0, 2.8),
]


def build():
    print("planned %.1fs" % sum(s[4] for s in SEGS))
    frames = []
    for idx, (kind, payload, cap, zoom, dur) in enumerate(SEGS):
        seg = render_segment(kind, payload, cap, zoom, dur, first=(idx == 0))
        if idx == 0 or len(seg) < FADE:
            frames.extend(seg)
            continue
        for k in range(FADE):
            a = frames[len(frames) - FADE + k].astype(np.float32)
            b = seg[k].astype(np.float32)
            w = (k + 1) / FADE
            frames[len(frames) - FADE + k] = (a * (1 - w) + b * w).astype(np.uint8)
        frames.extend(seg[FADE:])
        print(f"  seg {idx:02d} ok -> {len(frames)} frames")

    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise SystemExit("writer failed")
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    print("saved", OUT, f"{os.path.getsize(OUT)/1024/1024:.1f} MB",
          len(frames), "frames", f"{len(frames)/FPS:.1f}s")


if __name__ == "__main__":
    build()
