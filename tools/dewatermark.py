#!/usr/bin/env python3
"""dewatermark.py — 去除截图上的标注层（红箭头等）并清洗容器元数据。

为什么需要它：
    assets/*.png 是 README 用的界面截图。原图除了 UI 本身，还叠了一层
    标注笔迹（纯红 #FB3838 手绘箭头，同一个截图工具盖上去的），并且
    每次转发/复制都会连同这层笔迹一起被带走 —— 看着就像水印。

它做两件事：
    1. mask：按颜色族找出标注墨迹（饱和红），按连通域大小筛掉 UI 自带的
       红色元素（按钮文字、状态点），只保留成片的笔迹；再膨胀几像素吃掉
       抗锯齿光晕。
    2. inpaint：对每个待填像素，沿上下左右四个方向找最近的已知像素，
       取「两端颜色最接近」的那一对做线性插值。这样横穿 UI 直线边框时
       会沿着边框走，不会把边框抹成渐变。最后在 mask 内做两遍轻度平滑
       消掉接缝。
    3. strip：重新编码，只留 IHDR/IDAT/IEND，丢掉 tEXt/iTXt/zTXt/eXIf/
       tIME 等一切附属块（JPEG 同理丢 APPn/EXIF）。

用法：
    python tools/dewatermark.py assets/01-console.png [more.png ...]
    python tools/dewatermark.py --check assets/*.png          # 只检测不写
    python tools/dewatermark.py --backup-dir assets/_orig ...  # 先备份原图
    python tools/dewatermark.py --mask-rect 600,540,860,625 x.png  # 手动框
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import sys
from collections import deque

import numpy as np
from PIL import Image

# 标注笔迹的判定阈值。
# 截图工具的画笔是 #FB3838（251,56,56），非常纯；UI 里的红色元素
# 都比它浅（按钮描边 245,172,172）或偏橙（图标 250,131,72），
# 用「高 R + 低 G/B + 两通道接近」就能把笔迹和 UI 分开。
RED_R_MIN = 245
RED_G_MAX = 90
RED_B_MAX = 90
RED_GB_TOL = 25  # |g - b| 上限，排除橙红图标
MIN_BLOB_AREA = 250  # 小于此面积的红色连通域视为 UI 元素
MIN_BLOB_DIAG = 60  # 笔迹是长条，UI 红字/红点尺寸小


# ---------------------------------------------------------------- PNG 取证
def png_chunk_types(path: str) -> list[tuple[str, int]]:
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return []
    i, out = 8, []
    while i + 8 <= len(data):
        (length,) = struct.unpack(">I", data[i : i + 4])
        ctype = data[i + 4 : i + 8].decode("latin1")
        out.append((ctype, length))
        i += 12 + length
        if ctype == "IEND":
            break
    return out


def jpeg_segments(path: str) -> list[str]:
    data = open(path, "rb").read()
    if data[:2] != b"\xff\xd8":
        return []
    i, segs = 2, []
    while i + 1 < len(data):
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker in (0xD8, 0xD9):
            segs.append(f"{marker:02X}")
            i += 2
            continue
        (length,) = struct.unpack(">H", data[i + 2 : i + 4])
        segs.append(f"{marker:02X}")
        i += 2 + length
        if marker == 0xDA:
            break
    return segs


# ---------------------------------------------------------------- 标注检测
def red_mask(rgb: np.ndarray) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    return (
        (r >= RED_R_MIN)
        & (g <= RED_G_MAX)
        & (b <= RED_B_MAX)
        & (np.abs(g - b) <= RED_GB_TOL)
    )


def components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out: list[list[tuple[int, int]]] = []
    for y0 in range(h):
        row = mask[y0]
        for x0 in range(w):
            if not row[x0] or seen[y0, x0]:
                continue
            q = deque([(y0, x0)])
            seen[y0, x0] = True
            blob = []
            while q:
                y, x = q.popleft()
                blob.append((y, x))
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        nx = x + dx
                        if nx < 0 or nx >= w or seen[ny, nx] or not mask[ny, nx]:
                            continue
                        seen[ny, nx] = True
                        q.append((ny, nx))
            out.append(blob)
    return out


def annotation_mask(rgb: np.ndarray, rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    raw = red_mask(rgb)
    if rect is not None:
        x0, y0, x1, y1 = rect
        keep = np.zeros_like(raw)
        keep[y0:y1, x0:x1] = True
        raw &= keep
    h, w = raw.shape
    keep = np.zeros_like(raw)
    for blob in components(raw):
        ys = [p[0] for p in blob]
        xs = [p[1] for p in blob]
        diag = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5
        if len(blob) >= MIN_BLOB_AREA and diag >= MIN_BLOB_DIAG:
            for y, x in blob:
                keep[y, x] = True
    return keep


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, constant_values=False)
        acc = np.zeros_like(out)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc |= p[dy : dy + out.shape[0], dx : dx + out.shape[1]]
        out = acc
    return out


# ---------------------------------------------------------------- 结构感知填充
def inpaint(rgb: np.ndarray, mask: np.ndarray, reach: int = 96) -> np.ndarray:
    img = rgb.astype(np.float64).copy()
    known = ~mask
    todo = list(zip(*np.nonzero(mask)))
    h, w = mask.shape
    filled: list[tuple[int, int, np.ndarray]] = []

    def nearest(y: int, x: int, dy: int, dx: int):
        for k in range(1, reach + 1):
            ny, nx = y + dy * k, x + dx * k
            if ny < 0 or ny >= h or nx < 0 or nx >= w:
                return None
            if known[ny, nx]:
                return img[ny, nx]
        return None

    for y, x in todo:
        left = nearest(y, x, 0, -1)
        right = nearest(y, x, 0, 1)
        up = nearest(y, x, -1, 0)
        down = nearest(y, x, 1, 0)
        cands = []
        if left is not None and right is not None:
            cands.append((np.abs(left - right).max(), 0.5 * (left + right)))
        if up is not None and down is not None:
            cands.append((np.abs(up - down).max(), 0.5 * (up + down)))
        if not cands:
            singles = [c for c in (left, right, up, down) if c is not None]
            if not singles:
                filled.append((y, x, np.array([250.0, 250.0, 250.0])))
                continue
            filled.append((y, x, np.mean(singles, axis=0)))
            continue
        cands.sort(key=lambda t: t[0])
        filled.append((y, x, cands[0][1]))

    for y, x, val in filled:
        img[y, x] = val

    # mask 内轻度平滑，消掉插值接缝
    for _ in range(2):
        src = img.copy()
        p = np.pad(src, ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros_like(src)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc += p[dy : dy + h, dx : dx + w]
        avg = acc / 9.0
        blend = np.where(mask[:, :, None], 0.6 * src + 0.4 * avg, src)
        img = blend
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 主流程
def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def transplant(dst_rgb: np.ndarray, spec: str) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """从同源截图里逐像素搬一块 UI 回来，修掉插值擦伤的笔画。

    spec 形如 "assets/_orig/02-engage.png:28,105,77,115:302,123"：
    源文件 : 源矩形 x0,y0,x1,y1 : 目标左上角 x,y。
    为什么允许这么干：同一插件同一版式，两张截图里同一段标题的渲染
    像素完全一致（实测逐像素 err=0.0），所以源块就是真值，不需要猜字体。
    """
    src_path, src_rect, dst_xy = spec.split(":")
    x0, y0, x1, y1 = (int(v) for v in src_rect.split(","))
    dx, dy = (int(v) for v in dst_xy.split(","))
    src = Image.open(src_path).convert("RGB")
    block = np.asarray(src)[y0:y1, x0:x1]
    h, w = block.shape[:2]
    out = dst_rgb.copy()
    out[dy : dy + h, dx : dx + w] = block
    return out, (dx, dy, dx + w, dy + h)


def truth_fill(dst_rgb: np.ndarray, spec: str, grow: int = 3) -> tuple[np.ndarray, int]:
    """用同源截图当真理，覆盖修复结果。

    spec 形如 "assets/_orig/02-engage.png:274,18"：src.png:dx,dy，
    表示 dst(x,y) == src(x-dx, y-dy)。两张图是同一个插件面板的不同滚动位置，
    实测重叠区逐像素相同，所以除了源图自己画了箭头的地方，全部照抄源图。
    源图有箭头的位置跳过，保留插值结果。
    """
    src_path, off = spec.split(":")
    dx, dy = (int(v) for v in off.split(","))
    src = np.asarray(Image.open(src_path).convert("RGB"))
    sh, sw = src.shape[:2]
    dh, dw = dst_rgb.shape[:2]
    x0, y0 = max(dx, 0), max(dy, 0)
    x1, y1 = min(dx + sw, dw), min(dy + sh, dh)
    if x1 <= x0 or y1 <= y0:
        return dst_rgb, 0
    s = src[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    blocked = dilate(annotation_mask(s), grow)
    out = dst_rgb.copy()
    region = out[y0:y1, x0:x1]
    region[~blocked] = s[~blocked]
    out[y0:y1, x0:x1] = region
    return out, int((~blocked).sum())


def process(path: str, args) -> dict:
    im = Image.open(path)
    mode = im.mode
    has_alpha = mode in ("RGBA", "LA") or (mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    arr = np.asarray(im)
    rgb = arr[:, :, :3]
    rect = None
    if args.mask_rect:
        rect = tuple(int(v) for v in args.mask_rect.split(","))
    core = annotation_mask(rgb, rect)
    if core.sum() == 0 and not args.transplant:
        return {"path": path, "masked": 0, "skipped": True}
    m = dilate(core, args.grow)
    ys, xs = np.nonzero(m)
    out_rgb = inpaint(rgb, m) if core.sum() else rgb.copy()
    tbox = None
    if args.transplant:
        out_rgb, tbox = transplant(out_rgb, args.transplant)
    tfill = 0
    if args.truth:
        out_rgb, tfill = truth_fill(out_rgb, args.truth, args.grow)
    out = out_rgb if not has_alpha else np.dstack([out_rgb, arr[:, :, 3]])
    result = Image.fromarray(out.astype(np.uint8), "RGBA" if has_alpha else "RGB")
    if not args.check:
        result.save(path, format="PNG", optimize=True)
    return {
        "path": path,
        "masked": int(m.sum()),
        "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if m.any() else None,
        "transplant": tbox,
        "truth": tfill,
        "skipped": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", action="store_true", help="只报告，不写回")
    ap.add_argument("--grow", type=int, default=3, help="mask 膨胀半径(px)")
    ap.add_argument("--mask-rect", default=None, help="x0,y0,x1,y1 只在该区域内找笔迹")
    ap.add_argument("--backup-dir", default=None, help="写回前把原图复制到该目录")
    ap.add_argument(
        "--transplant",
        default=None,
        help="同源像素转印：src.png:x0,y0,x1,y1:dx,dy —— 修掉插值擦伤的 UI 文字",
    )
    ap.add_argument(
        "--truth",
        default=None,
        help="同源图当真理：src.png:dx,dy —— dst(x,y)=src(x-dx,y-dy)，跳过源图自身标注",
    )
    args = ap.parse_args()

    if args.backup_dir and not args.check:
        os.makedirs(args.backup_dir, exist_ok=True)

    bad = 0
    for path in args.files:
        before = sha(path)
        if args.backup_dir and not args.check:
            shutil.copy2(path, os.path.join(args.backup_dir, os.path.basename(path)))
        info = process(path, args)
        after = sha(path)
        if path.lower().endswith(".png"):
            chunks = png_chunk_types(path)
            ancillary = [c for c, _ in chunks if c not in ("IHDR", "IDAT", "IEND")]
        else:
            ancillary = [s for s in jpeg_segments(path) if s not in ("D8", "D9", "E0", "DB", "C0", "C4", "DA")]
        if info["skipped"]:
            print(f"[clean ] {path}  — 未检出标注层，未改动")
        else:
            print(
                f"[fixed] {path}  — 覆盖 {info['masked']} px, "
                f"bbox {info['bbox']}, {before[:12]} -> {after[:12]}"
            )
            if info.get("transplant"):
                print(f"         转印 UI 块: {info['transplant']}")
            if info.get("truth"):
                print(f"         同源真理回填: {info['truth']} px")
        if ancillary:
            print(f"         ! 仍有附属块: {ancillary}")
            bad += 1
        # 复检：写回后不应再有笔迹
        if not args.check:
            rgb2 = np.asarray(Image.open(path).convert("RGB"))
            left = int(annotation_mask(rgb2).sum())
            print(f"         复检剩余笔迹像素: {left}")
            if left:
                bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
