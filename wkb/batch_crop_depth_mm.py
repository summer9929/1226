# -*- coding: utf-8 -*-
"""
batch_crop_depth_mm.py
======================
RGB-D 分割数据集纯几何裁剪 + 深度单位改写（1/256 m -> uint16 毫米）+ 相机内参更新 + 完整校验。

输入 : segdataodin (training/validation/testing x image_data/dense_depth/gt_image)
输出 : segodincut  (同层级/同文件名，纯裁剪 1280x960，深度改为 uint16 毫米)
内参 : segodincut/calib_1280x960.yaml
日志 : 本脚本同目录 crop_depth_mm_run.log
报告 : 本脚本同目录 crop_depth_mm_report.md

只读 segdataodin，绝不修改/移动/删除其内部任何文件；只在 segodincut 新增。
"""
import os
import sys
import time
import struct
import random
import multiprocessing

import numpy as np
from PIL import Image

# ============================== 配置 ==============================
SRC_ROOT = r"E:\Axiangmu\DeepLabV3Plus-Pytorch-master\segdataodin"
DST_ROOT = r"E:\Axiangmu\DeepLabV3Plus-Pytorch-master\segodincut"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录 (wkb)

SPLITS = ["training", "validation", "testing"]
SUBDIRS = ["image_data", "dense_depth", "gt_image"]

# 裁剪框 (left, top, right, bottom)，PIL crop 语义：半开区间 [left,right) x [top,bottom)
BOX = (160, 336, 1440, 1296)
X0, Y0, X1, Y1 = BOX
SRC_W, SRC_H = 1600, 1296
DST_W, DST_H = X1 - X0, Y1 - Y0   # 1280 x 960

# 深度编码
RAW_SCALE = 256.0    # 1 LSB = 1/256 m
MM_SCALE = 1000.0    # 目标单位：毫米
SCALE_FACTOR = MM_SCALE / RAW_SCALE   # = 3.90625

CALIB_SRC = os.path.join(SRC_ROOT, "calib.yaml")
CALIB_DST = os.path.join(DST_ROOT, "calib_1280x960.yaml")
LOG_PATH = os.path.join(OUT_DIR, "crop_depth_mm_run.log")
REPORT_PATH = os.path.join(OUT_DIR, "crop_depth_mm_report.md")

# 源 calib.yaml 数值（原样保留，仅 u0/v0 平移）
CALIB = dict(
    cam_model="FishPoly",
    A11=7.3401879049619924e+02,
    A12=1.6823885864965976e-01,
    A22=7.3383968736989050e+02,
    u0=8.1612579531043627e+02,
    v0=6.5765952634419887e+02,
    k2=-3.2998281196087577e-03,
    k3=3.3192461645844147e-04,
    k4=-3.5991566775045274e-02,
    k5=3.5301262295861793e-02,
    k6=-1.8951873059740637e-02,
    k7=2.8504685470708848e-03,
    p1=0.0,
    p2=0.0,
    rms_error_px=0.105790,
    median_error_px=0.077778,
    isFast=0,
    numDiff=3000,
    maxIncidentAngle=120,
)
TCL_0 = [
    -0.02181, -0.99976, 0.00012, 0.05316,
    0.00553, -0.00024, -0.99998, -0.00178,
    0.99975, -0.02181, 0.00553, -0.01234,
    0.0, 0.0, 0.0, 1.0,
]

RANDOM_SEED = 42


# ============================== 工具函数 ==============================
class Tee:
    """同时写 stdout 与日志文件。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def png_bit_depth(path):
    """读取 PNG IHDR 的 bit depth。"""
    with open(path, "rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            return None
        ln = struct.unpack(">I", f.read(4))[0]
        typ = f.read(4)
        if typ != b"IHDR":
            return None
        data = f.read(ln)
        w, h, bd, ct, comp, filt, inter = struct.unpack(">IIBBBBB", data)
        return bd


def load_depth_u16(path):
    """以 uint16 读取 16 位灰度深度 PNG（等价 convert('I;16')，禁止 8bit 下采样）。"""
    im = Image.open(path)
    im.load()
    return np.asarray(im.convert("I;16"), dtype=np.uint16)


def raw_to_mm(raw_u16):
    """深度改写：mm = floor(raw * 1000/256 + 0.5)，用 float64 中间量，raw==0 保持 0。"""
    rawf = raw_u16.astype(np.float64)
    mmf = np.floor(rawf * SCALE_FACTOR + 0.5)
    over = mmf > 65535.0
    if over.any():
        n = int(over.sum())
        raise RuntimeError(
            f"深度换算溢出：{n} 个像素 mm > 65535（源 max_raw={int(raw_u16.max())}，"
            f"对应 {mmf.max():.0f} mm），禁止静默 clip。"
        )
    return mmf.astype(np.uint16)


def _save_with_retry(save_fn, dst, retries=6, base_delay=0.5):
    """覆盖写入时对 Windows 瞬时文件锁（索引/杀软）做退避重试。"""
    for i in range(retries):
        try:
            save_fn()
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(base_delay * (i + 1))


def worker(args):
    """单个文件任务：读取 -> 纯裁剪 -> （深度）单位改写 -> 写入 segodincut。"""
    split, sub, fname = args
    src = os.path.join(SRC_ROOT, split, sub, fname)
    dst = os.path.join(DST_ROOT, split, sub, fname)
    if sub == "dense_depth":
        im = Image.open(src)
        im.load()
        cropped = im.crop(BOX)                 # PIL 纯裁剪，mode I，1280x960
        raw = np.asarray(cropped).astype(np.uint16)
        mm = raw_to_mm(raw)
        _save_with_retry(lambda: Image.fromarray(mm, mode="I;16").save(dst), dst)
    else:
        im = Image.open(src)
        im.load()
        cropped = im.crop(BOX)
        _save_with_retry(lambda: cropped.save(dst), dst)   # RGB / L(或P, 保留 palette)
    return split, sub, fname


# ============================== 预检 ==============================
def precheck():
    print("=" * 72)
    print("阶段 0 / 预检")
    print("=" * 72)
    inventory = {split: {sub: [] for sub in SUBDIRS} for split in SPLITS}
    problems = []

    for split in SPLITS:
        for sub in SUBDIRS:
            d = os.path.join(SRC_ROOT, split, sub)
            if not os.path.isdir(d):
                problems.append(f"目录缺失: {split}/{sub}")
                continue
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
            inventory[split][sub] = files
            print(f"  {split}/{sub}: {len(files)} 文件")

    # 逐文件校验尺寸 / 模式 / 位深 / 值域
    print("\n  [1] 逐文件校验尺寸与模式 ...")
    depth_minmax = {}   # split -> (max_raw, min_nonzero)
    for split in SPLITS:
        mx = 0
        mn = None
        for sub in SUBDIRS:
            for fname in inventory[split][sub]:
                p = os.path.join(SRC_ROOT, split, sub, fname)
                try:
                    im = Image.open(p)
                    im.load()
                    size, mode = im.size, im.mode
                    if size != (SRC_W, SRC_H):
                        problems.append(f"{split}/{sub}/{fname}: 尺寸 {size} != {(SRC_W, SRC_H)}")
                        continue
                    if sub == "image_data":
                        if mode != "RGB":
                            problems.append(f"{split}/{sub}/{fname}: mode={mode} != RGB")
                    elif sub == "dense_depth":
                        bd = png_bit_depth(p)
                        if bd != 16:
                            problems.append(f"{split}/{sub}/{fname}: 位深 {bd} != 16")
                        if mode not in ("I", "I;16", "I;16B", "I;16L"):
                            problems.append(f"{split}/{sub}/{fname}: mode={mode} 非 16bit 深度模式")
                        arr = np.asarray(im.convert("I;16"), dtype=np.uint16)
                        if arr.size and (arr.min() < 0 or arr.max() > 65535):
                            problems.append(
                                f"{split}/{sub}/{fname}: 值域越界 uint16 min={arr.min()} max={arr.max()}"
                            )
                        v = arr[arr > 0]
                        if v.size:
                            mx = max(mx, int(v.max()))
                            mn = int(v.min()) if mn is None else min(mn, int(v.min()))
                    else:  # gt_image
                        if mode not in ("L", "P", "I", "I;16"):
                            problems.append(f"{split}/{sub}/{fname}: mode={mode} 非整数标签模式")
                        arr = np.asarray(im)
                        if arr.dtype.kind not in "iu":
                            problems.append(f"{split}/{sub}/{fname}: dtype={arr.dtype} 非整数标签")
                except Exception as e:
                    problems.append(f"{split}/{sub}/{fname}: 读取异常 {e}")
        depth_minmax[split] = (mx, mn)

    if problems:
        print(f"\n[FAIL] 预检失败，共 {len(problems)} 个问题，前 20 个：")
        for pr in problems[:20]:
            print("   -", pr)
        sys.exit(1)

    # 逐 split 深度量级断言（不会溢出 uint16）
    print("\n  [2] 深度量级逐 split 断言 ...")
    for split in SPLITS:
        mx, mn = depth_minmax[split]
        mm_max = int(np.floor(float(mx) * SCALE_FACTOR + 0.5))
        mm_min = int(np.floor(float(mn) * SCALE_FACTOR + 0.5)) if mn is not None else None
        print(f"  {split}: 源 raw 非零 max={mx} ({mx/256:.3f} m) min={mn} ({mn/256:.4f} m)"
              f"  -> mm max={mm_max} min={mm_min}")
        if mm_max > 65535:
            print(f"[FAIL] {split}: 换算 max {mm_max} mm > 65535，将溢出")
            sys.exit(1)

    # id 齐全性（同 split 三类目录）
    print("\n  [3] id 齐全性检查 ...")
    for split in SPLITS:
        sets = {sub: set(os.path.splitext(f)[0] for f in inventory[split][sub]) for sub in SUBDIRS}
        allids = set().union(*sets.values())
        ok = True
        for sub in SUBDIRS:
            missing = allids - sets[sub]
            if missing:
                ok = False
                problems.append(f"{split}/{sub} 缺失 {len(missing)} 个 id")
        if not (sets["image_data"] == sets["dense_depth"] == sets["gt_image"]):
            ok = False
            problems.append(f"{split}: 三类目录 id 不一致")
        if ok:
            print(f"  {split}: 三类目录 id 完全一致（各 {len(allids)}）")

    # split 之间重叠
    print("\n  [4] split 之间 id 重叠检查 ...")
    split_ids = {
        split: set(os.path.splitext(f)[0] for f in inventory[split]["image_data"])
        for split in SPLITS
    }
    overlap = False
    for i in range(len(SPLITS)):
        for j in range(i + 1, len(SPLITS)):
            inter = split_ids[SPLITS[i]] & split_ids[SPLITS[j]]
            if inter:
                overlap = True
                problems.append(f"{SPLITS[i]} ∩ {SPLITS[j]} = {len(inter)}")
            print(f"  {SPLITS[i]} ∩ {SPLITS[j]} = {len(inter)}")
    total = sum(len(v) for v in split_ids.values())
    print(f"  总 id 数 = {total}")

    if problems:
        print(f"\n[FAIL] 预检失败，共 {len(problems)} 个问题，前 20 个：")
        for pr in problems[:20]:
            print("   -", pr)
        sys.exit(1)

    print("\n[PASS] 预检全部通过。")
    return inventory, total, depth_minmax


# ============================== 处理 ==============================
def run_processing(inventory, workers):
    print("\n" + "=" * 72)
    print(f"阶段 1 / 处理（多进程，进程数 = {workers}）")
    print("=" * 72)

    # 预建输出目录
    for split in SPLITS:
        for sub in SUBDIRS:
            os.makedirs(os.path.join(DST_ROOT, split, sub), exist_ok=True)

    total_all = sum(len(inventory[s][sub]) for s in SPLITS for sub in SUBDIRS)
    done_all = 0
    t0 = time.time()
    with multiprocessing.Pool(processes=workers) as pool:
        for split in SPLITS:
            tasks = [
                (split, sub, fname)
                for sub in SUBDIRS
                for fname in inventory[split][sub]
            ]
            total = len(tasks)
            done = 0
            ts = time.time()
            for res in pool.imap_unordered(worker, tasks, chunksize=4):
                done += 1
                done_all += 1
                if done % 25 == 0 or done == total:
                    print(f"  [{split}] {done}/{total}  已用时 {time.time()-ts:.1f}s")
            print(f"  [{split}] 完成 {total}/{total}  本 split 耗时 {time.time()-ts:.2f}s")
    print(f"  总计 {done_all}/{total_all} 文件，总耗时 {time.time()-t0:.2f}s")


# ============================== 后校验 ==============================
def run_validation(inventory):
    print("\n" + "=" * 72)
    print("阶段 2 / 后校验")
    print("=" * 72)
    R = {}  # 校验结果容器

    rng = random.Random(RANDOM_SEED)

    # ---- 2.1 数量 ----
    print("\n  [1] 数量校验")
    R["count"] = {}
    for split in SPLITS:
        row = {}
        for sub in SUBDIRS:
            nin = len(inventory[split][sub])
            nout = len([f for f in os.listdir(os.path.join(DST_ROOT, split, sub))
                        if f.lower().endswith(".png")])
            row[sub] = (nin, nout, nin == nout)
            print(f"  {split}/{sub}: 输入 {nin} -> 输出 {nout}  {'OK' if nin == nout else 'FAIL'}")
        R["count"][split] = row

    # ---- 2.2 尺寸 / dtype ----
    print("\n  [2] 尺寸与 dtype 校验（全量）")
    size_ok = True
    depth_dtype_ok = True
    depth_mode_note = set()
    for split in SPLITS:
        for sub in SUBDIRS:
            for fname in inventory[split][sub]:
                p = os.path.join(DST_ROOT, split, sub, fname)
                im = Image.open(p)
                im.load()
                if im.size != (DST_W, DST_H):
                    size_ok = False
                    print(f"  FAIL 尺寸 {split}/{sub}/{fname}: {im.size}")
                if sub == "dense_depth":
                    depth_mode_note.add(im.mode)
                    bd = png_bit_depth(p)
                    arr = np.asarray(im.convert("I;16"), dtype=np.uint16)
                    if arr.dtype != np.uint16 or bd != 16:
                        depth_dtype_ok = False
                        print(f"  FAIL depth {split}/{fname}: dtype={arr.dtype} bitdepth={bd}")
    R["size_ok"] = size_ok
    R["depth_16bit_ok"] = depth_dtype_ok
    R["depth_mode"] = sorted(depth_mode_note)
    print(f"  输出尺寸全部 {DST_W}x{DST_H}: {'OK' if size_ok else 'FAIL'}")
    print(f"  深度输出位深16/uint16: {'OK' if depth_dtype_ok else 'FAIL'}"
          f"（PIL 读作 mode={sorted(depth_mode_note)}，convert('I;16') 后 dtype=uint16）")

    # ---- 2.3~2.6 深度逐帧校验（全量） ----
    print("\n  [3-6] 深度逐帧校验（有效掩码 / 往返 / 单调 / 统计，全量）")
    mask_ok = True
    roundtrip_ok = True
    monotonic_ok = True
    src_uniq_all = set()
    dst_uniq_all = set()
    low8_all = set()
    src_zero_total = 0
    dst_zero_total = 0
    src_pix_total = 0
    gmax = 0
    gmin = None

    for split in SPLITS:
        smax = 0
        smin = None
        dmax = 0
        dmin = None
        suniq = set()
        duniq = set()
        slow8 = set()
        s_zero = 0
        d_zero = 0
        s_pix = 0
        for fname in inventory[split]["dense_depth"]:
            src_crop = load_depth_u16(os.path.join(SRC_ROOT, split, "dense_depth", fname))[Y0:Y1, X0:X1]
            dst = load_depth_u16(os.path.join(DST_ROOT, split, "dense_depth", fname))
            # 有效掩码
            if not np.array_equal((dst > 0), (src_crop > 0)):
                mask_ok = False
                print(f"  FAIL 掩码 {split}/{fname}")
            if int((dst == 0).sum()) != int((src_crop == 0).sum()):
                mask_ok = False
                print(f"  FAIL 零值数 {split}/{fname}")
            # 往返
            recon = np.round(dst.astype(np.float64) * (RAW_SCALE / MM_SCALE)).astype(np.uint16)
            if not np.array_equal(recon, src_crop):
                roundtrip_ok = False
                print(f"  FAIL 往返 {split}/{fname}")
            # 单调性（有效像素排序逐元素相等）
            sv = src_crop[src_crop > 0]
            dv = dst[dst > 0]
            if not np.array_equal(np.argsort(sv, kind="stable"), np.argsort(dv, kind="stable")):
                monotonic_ok = False
                print(f"  FAIL 单调 {split}/{fname}")
            # 统计
            svn = src_crop[src_crop > 0]
            dvn = dst[dst > 0]
            if svn.size:
                smax = max(smax, int(svn.max()))
                smin = int(svn.min()) if smin is None else min(smin, int(svn.min()))
                dmax = max(dmax, int(dvn.max()))
                dmin = int(dvn.min()) if dmin is None else min(dmin, int(dvn.min()))
                suniq.update(np.unique(svn).tolist())
                duniq.update(np.unique(dvn).tolist())
                slow8.update((svn & 0xFF).tolist())
                src_uniq_all.update(np.unique(svn).tolist())
                dst_uniq_all.update(np.unique(dvn).tolist())
                low8_all.update((svn & 0xFF).tolist())
            s_zero += int((src_crop == 0).sum())
            d_zero += int((dst == 0).sum())
            s_pix += src_crop.size

        src_zero_total += s_zero
        dst_zero_total += d_zero
        src_pix_total += s_pix
        if smax:
            gmax = max(gmax, smax)
            gmin = smin if gmin is None else min(gmin, smin)
        R.setdefault("depth_stats", {})[split] = dict(
            src_max=smax, src_min=smin, dst_max=dmax, dst_min=dmin,
            src_uniq=len(suniq), dst_uniq=len(duniq), low8=len(slow8),
            zero=s_zero, pix=s_pix,
        )
        print(f"  {split}: src raw nz max={smax} min={smin} | out mm nz max={dmax} min={dmin}"
              f" | unique src={len(suniq)} dst={len(duniq)} | 低8位取值种数={len(slow8)}")

    R["mask_ok"] = mask_ok
    R["roundtrip_ok"] = roundtrip_ok
    R["monotonic_ok"] = monotonic_ok
    R["src_uniq_total"] = len(src_uniq_all)
    R["dst_uniq_total"] = len(dst_uniq_all)
    R["low8_total"] = len(low8_all)
    R["zero_ratio"] = src_zero_total / src_pix_total if src_pix_total else 0.0
    R["gmax_raw"] = gmax
    R["gmin_raw"] = gmin

    print(f"  [掩码] 有效掩码逐像素相等 & 零值数相同: {'OK' if mask_ok else 'FAIL'}")
    print(f"  [往返] round(out*256/1000).astype(uint16) == src_crop 全量: {'OK' if roundtrip_ok else 'FAIL'}")
    print(f"  [单调] 有效像素 argsort 逐元素相等: {'OK' if monotonic_ok else 'FAIL'}")
    print(f"  [统计] 全局 src raw nz max={gmax} min={gmin} | 零值占比={R['zero_ratio']*100:.2f}%"
          f" | unique src={R['src_uniq_total']} dst={R['dst_uniq_total']}"
          f" | 低8位取值种数={R['low8_total']}")

    # ---- 2.7 非深度类逐像素等价（随机 3 组） ----
    print("\n  [7] 非深度类逐像素等价（随机 3 组 id）")
    all_ids = sorted(set(os.path.splitext(f)[0] for f in inventory["training"]["image_data"]))
    sample = rng.sample(all_ids, min(3, len(all_ids)))
    eq_ok = True
    for sid in sample:
        for sub in ("image_data", "gt_image"):
            # 源裁剪区（用 numpy 切片，与 PIL crop 等价）
            im = Image.open(os.path.join(SRC_ROOT, "training", sub, sid + ".png"))
            im.load()
            src_arr = np.asarray(im)
            src_crop = src_arr[Y0:Y1, X0:X1]
            # 输出
            imo = Image.open(os.path.join(DST_ROOT, "training", sub, sid + ".png"))
            imo.load()
            out_arr = np.asarray(imo)
            ok = np.array_equal(src_crop, out_arr)
            eq_ok = eq_ok and ok
            print(f"  {sub}/{sid}.png: src_crop {src_crop.shape} == out {out_arr.shape} : {'OK' if ok else 'FAIL'}")
    R["nondepth_eq_ok"] = eq_ok

    # ---- 2.8 GT 类别统计（抽 5 帧） ----
    print("\n  [8] GT 类别统计（抽 5 帧）")
    gt_sample = rng.sample(all_ids, min(5, len(all_ids)))
    gt_ok = True
    gt_rows = []
    for sid in gt_sample:
        im = Image.open(os.path.join(SRC_ROOT, "training", "gt_image", sid + ".png"))
        im.load()
        src_crop = np.asarray(im)[Y0:Y1, X0:X1]
        imo = Image.open(os.path.join(DST_ROOT, "training", "gt_image", sid + ".png"))
        imo.load()
        out = np.asarray(imo)
        usrc, csrc = np.unique(src_crop, return_counts=True)
        uout, cout = np.unique(out, return_counts=True)
        ok = np.array_equal(usrc, uout) and np.array_equal(csrc, cout)
        gt_ok = gt_ok and ok
        cnt = {int(k): int(v) for k, v in zip(usrc, csrc)}
        gt_rows.append((sid, cnt, ok))
        print(f"  {sid}.png: 唯一类={usrc.tolist()} 各类像素数={cnt} : {'OK' if ok else 'FAIL'}")
    R["gt_ok"] = gt_ok
    R["gt_rows"] = gt_rows

    print("\n" + "-" * 72)
    overall = all([
        all(c[2] for row in R["count"].values() for c in row.values()),
        R["size_ok"], R["depth_16bit_ok"], R["mask_ok"], R["roundtrip_ok"],
        R["monotonic_ok"], R["nondepth_eq_ok"], R["gt_ok"],
    ])
    R["overall"] = overall
    print("校验总结论: " + ("ALL PASS" if overall else "存在 FAIL"))
    return R


# ============================== 生成 calib ==============================
def write_calib():
    u0_new = CALIB["u0"] - X0   # 816.12579531043627 - 160
    v0_new = CALIB["v0"] - Y0   # 657.65952634419887 - 336

    def r(x):
        return repr(float(x))

    def g16(x):
        # 16 位有效数字，匹配用户指定 u0/v0 与既有派生 calib 的精度
        return format(float(x), ".16g")

    lines = []
    lines.append("# Derived calibration; original error statistics are retained for provenance.")
    lines.append("cam_num: 1")
    lines.append("img_topic_0: /camera/rgb")
    lines.append("Tcl_0:")
    for v in TCL_0:
        lines.append(f"- {r(v)}")
    lines.append("cam_0:")
    lines.append(f"  cam_model: {CALIB['cam_model']}")
    lines.append(f"  image_width: {DST_W}")
    lines.append(f"  image_height: {DST_H}")
    lines.append(f"  k2: {r(CALIB['k2'])}")
    lines.append(f"  k3: {r(CALIB['k3'])}")
    lines.append(f"  k4: {r(CALIB['k4'])}")
    lines.append(f"  k5: {r(CALIB['k5'])}")
    lines.append(f"  k6: {r(CALIB['k6'])}")
    lines.append(f"  k7: {r(CALIB['k7'])}")
    lines.append(f"  p1: {r(CALIB['p1'])}")
    lines.append(f"  p2: {r(CALIB['p2'])}")
    lines.append(f"  A11: {r(CALIB['A11'])}")
    lines.append(f"  A12: {r(CALIB['A12'])}")
    lines.append(f"  A22: {r(CALIB['A22'])}")
    lines.append(f"  u0: {g16(u0_new)}")
    lines.append(f"  v0: {g16(v0_new)}")
    lines.append(f"  rms_error_px: {r(CALIB['rms_error_px'])}")
    lines.append(f"  median_error_px: {r(CALIB['median_error_px'])}")
    lines.append(f"  isFast: {CALIB['isFast']}")
    lines.append(f"  numDiff: {CALIB['numDiff']}")
    lines.append(f"  maxIncidentAngle: {CALIB['maxIncidentAngle']}")
    lines.append("segmentation_preprocessing:")
    lines.append("  source_size_hw:")
    lines.append(f"  - {SRC_H}")
    lines.append(f"  - {SRC_W}")
    lines.append("  crop_box_ltrb:")
    lines.append(f"  - {X0}")
    lines.append(f"  - {Y0}")
    lines.append(f"  - {X1}")
    lines.append(f"  - {Y1}")
    lines.append("  crop_size_hw:")
    lines.append(f"  - {DST_H}")
    lines.append(f"  - {DST_W}")
    lines.append("  output_size_hw:")
    lines.append(f"  - {DST_H}")
    lines.append(f"  - {DST_W}")
    lines.append("  pixel_convention: '整数像素中心；仅裁剪，无重采样'")
    lines.append("  depth_encoding:")
    lines.append("    raw: z_mm")
    lines.append("    scale: 1000")
    lines.append("    zero: no_return")
    lines.append("  error_statistics_note: 'rms_error_px / median_error_px 为原始标定统计，未重新拟合'")
    lines.append(f"  source_calibration: '{CALIB_SRC}'")

    content = "\n".join(lines) + "\n"
    with open(CALIB_DST, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"\n已写入内参文件: {CALIB_DST}")
    return u0_new, v0_new


# ============================== 生成报告 ==============================
def write_report(inventory, workers, R, u0_new, v0_new, elapsed_all, depth_minmax):
    def r(x):
        return repr(float(x))

    def g16(x):
        return format(float(x), ".16g")
    L = []
    L.append("# segodincut 裁剪与深度单位改写 — 校验报告\n")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 脚本：`wkb/batch_crop_depth_mm.py`")
    L.append(f"- 源目录：`{SRC_ROOT}`")
    L.append(f"- 目标目录：`{DST_ROOT}`")
    L.append(f"- 处理进程数：{workers}，总耗时：{elapsed_all:.2f}s\n")

    L.append("## 1. 裁剪与改写规则\n")
    L.append("- 裁剪框 `(left, top, right, bottom) = (160, 336, 1440, 1296)`，输出 `1280 x 960`。")
    L.append("- 横向 1600→1280：左右各去 160，严格对称；纵向 1296→960：仅去顶部 336 行，保留底部 960 行（y∈[336,1296)）。")
    L.append("- 纯几何裁剪，无 resize/插值/抗锯齿/平滑/锐化/畸变校正；三类图同一 crop box，像素级对齐。")
    L.append("- 深度改写：`mm = floor(raw * 1000/256 + 0.5)`，float64 中间量，输出 uint16 单通道 16 位 PNG；`raw==0` 保持 0。\n")

    L.append("## 2. 输入/输出数量\n")
    L.append("| split | 子目录 | 输入 | 输出 | 一致 |")
    L.append("|---|---|---|---|---|")
    for split in SPLITS:
        for sub in SUBDIRS:
            nin, nout, ok = R["count"][split][sub]
            L.append(f"| {split} | {sub} | {nin} | {nout} | {'✅' if ok else '❌'} |")
    L.append("")

    L.append("## 3. 尺寸与位深\n")
    L.append(f"- 输出尺寸全部 `{DST_W} x {DST_H}`：{'✅' if R['size_ok'] else '❌'}")
    L.append(f"- 深度输出 16 位单通道 PNG、uint16：{'✅' if R['depth_16bit_ok'] else '❌'}"
             f"（PIL 读作 mode={R['depth_mode']}，`convert('I;16')` 后 dtype=uint16，与源 dense_depth 一致）\n")

    L.append("## 4. 深度校验结论\n")
    L.append(f"- 有效掩码 `out>0 == src_crop>0` 逐像素相等、零值数相同：{'✅' if R['mask_ok'] else '❌'}")
    L.append(f"- 往返无损 `round(out*256/1000).astype(uint16) == src_crop`：{'✅' if R['roundtrip_ok'] else '❌'}")
    L.append(f"- 单调性（有效像素 argsort 逐元素相等）：{'✅' if R['monotonic_ok'] else '❌'}\n")

    L.append("### 4.1 深度统计前后对比\n")
    L.append("| split | 源 raw 非零 max | 源 raw 非零 min | 输出 mm 非零 max | 输出 mm 非零 min | unique(src) | unique(dst) | 低8位取值种数 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for split in SPLITS:
        s = R["depth_stats"][split]
        L.append(f"| {split} | {s['src_max']} ({s['src_max']/256:.3f} m) | {s['src_min']} ({s['src_min']/256:.4f} m) "
                 f"| {s['dst_max']} ({s['dst_max']/1000:.3f} m) | {s['dst_min']} ({s['dst_min']/1000:.4f} m) "
                 f"| {s['src_uniq']} | {s['dst_uniq']} | {s['low8']} |")
    L.append("")
    gmax = R["gmax_raw"]; gmin = R["gmin_raw"]
    L.append(f"- 全局：源 raw 非零 max = {gmax}（{gmax/256:.3f} m → {int(np.floor(gmax*SCALE_FACTOR+0.5))} mm），"
             f"min = {gmin}（{gmin/256:.4f} m → {int(np.floor(gmin*SCALE_FACTOR+0.5))} mm）。")
    # 说明全图与裁剪区最小非零值的差异
    full_min = min((v[1] for v in depth_minmax.values() if v[1] is not None), default=None)
    if full_min is not None:
        L.append(f"- 全图（1600x1296，未裁剪）最小非零 raw = {full_min}"
                 f"（{full_min/256:.4f} m → {int(np.floor(full_min*SCALE_FACTOR+0.5))} mm）；"
                 f"裁剪后可见区（1280x960）最小非零 raw = {gmin}。"
                 f"二者差异说明全局最小深度像素落在被裁掉的上/左右边缘区，属正常现象。")
    L.append(f"- 零值占比 = {R['zero_ratio']*100:.2f}%（原始无回波像素，改写前后数量一致）。")
    L.append(f"- 全局 unique 值个数：源 raw = {R['src_uniq_total']}，输出 mm = {R['dst_uniq_total']}。")
    L.append(f"- 源深度低 8 位取值种数 = {R['low8_total']}（≤256）。")
    L.append("- 细粒度说明：`raw→mm` 为严格单调且单射的整数映射（步长约 3.90625 mm），")
    L.append("  每个 distinct 的 raw 值映射到 distinct 的 mm 值，故 unique 值个数在有效范围内完全保留；")
    L.append(f"  低 8 位 256 种取值中实际出现 {R['low8_total']} 种，其区分能力以 1 mm 精度无损转存到 mm 编码，往返校验为 True 即证明信息无损失。\n")

    L.append("## 5. 非深度类逐像素等价\n")
    L.append(f"- 随机 3 组 id，`image_data`(RGB) 与 `gt_image` 源裁剪区 `[336:1296,160:1440]` 与输出 `np.array_equal`：{'✅' if R['nondepth_eq_ok'] else '❌'}\n")

    L.append("## 6. GT 类别统计（抽 5 帧）\n")
    L.append("| 帧 id | 唯一类别集合与各类像素数 | 一致 |")
    L.append("|---|---|---|")
    for sid, cnt, ok in R["gt_rows"]:
        L.append(f"| {sid} | {cnt} | {'✅' if ok else '❌'} |")
    L.append(f"\n- GT 类别统计与源裁剪区完全一致：{'✅' if R['gt_ok'] else '❌'}\n")

    L.append("## 7. 相机内参 calib_1280x960.yaml\n")
    L.append("| 字段 | 原值 | 新值 | 说明 |")
    L.append("|---|---|---|---|")
    L.append(f"| image_width | {SRC_W} | {DST_W} | 裁剪 |")
    L.append(f"| image_height | {SRC_H} | {DST_H} | 裁剪 |")
    L.append(f"| u0 | {r(CALIB['u0'])} | {g16(u0_new)} | -160 |")
    L.append(f"| v0 | {r(CALIB['v0'])} | {g16(v0_new)} | -336 |")
    L.append(f"| A11 | {r(CALIB['A11'])} | {r(CALIB['A11'])} | 原样保留 |")
    L.append(f"| A12 | {r(CALIB['A12'])} | {r(CALIB['A12'])} | 原样保留 |")
    L.append(f"| A22 | {r(CALIB['A22'])} | {r(CALIB['A22'])} | 原样保留 |")
    L.append(f"| cam_model | {CALIB['cam_model']} | {CALIB['cam_model']} | 原样保留（纯裁剪 s=1，焦距/鱼眼系数不变） |")
    L.append(f"| k2..k7 / p1 / p2 / Tcl_0 | — | — | 原样保留 |")
    L.append(f"| rms_error_px / median_error_px | {r(CALIB['rms_error_px'])} / {r(CALIB['median_error_px'])} | 同左 | 原始标定统计，未重新拟合 |\n")

    L.append("## 8. ⚠️ 重要提示\n")
    L.append("1. **segodincut 的深度已是毫米（uint16）**，训练/推理时 `PreprocessConfig.depth_scale` 必须设为 **1000**，")
    L.append("   且 `depth_mean` / `depth_std` 需按毫米量级重新统计，禁止沿用原 256 量级。")
    L.append("2. **禁止与原始 segdataodin（scale=256）混用**：两份数据的深度编码单位不同，混喂会导致深度尺度错 3.9 倍。")
    L.append("3. 本次**未修改** `main.py`、训练配置，也未修改网络的任何参数与任何文件；仅新增 `segodincut/` 与 `wkb/` 内产物。")
    L.append("4. 校准说明：本裁剪为纯平移裁剪（无缩放、无畸变校正），焦距 A11/A12/A22 与鱼眼畸变系数 k2..k7/p1/p2 不变，")
    L.append("   仅主点 u0/v0 随裁剪原点平移；`rms_error_px`/`median_error_px` 为原始标定统计，未重新拟合。\n")

    content = "\n".join(L)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"已写入校验报告: {REPORT_PATH}")


# ============================== 主流程 ==============================
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    logf = open(LOG_PATH, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, logf)

    t_all = time.time()
    print("=" * 72)
    print("RGB-D 数据集纯几何裁剪 + 深度单位改写 (1/256 m -> uint16 mm)")
    print("=" * 72)
    print(f"源目录: {SRC_ROOT}")
    print(f"目标目录: {DST_ROOT}")
    print(f"裁剪框: {BOX}  输出: {DST_W}x{DST_H}")
    print(f"深度改写: mm = floor(raw * {MM_SCALE:.0f}/{RAW_SCALE:.0f} + 0.5)")
    print(f"启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    inventory, total, depth_minmax = precheck()

    workers = min(multiprocessing.cpu_count() or 1, 8)
    run_processing(inventory, workers)

    R = run_validation(inventory)

    u0_new, v0_new = write_calib()

    elapsed_all = time.time() - t_all
    write_report(inventory, workers, R, u0_new, v0_new, elapsed_all, depth_minmax)

    print("\n" + "=" * 72)
    print(f"全部完成，总耗时 {elapsed_all:.2f}s")
    print(f"校验总结论: {'ALL PASS' if R['overall'] else '存在 FAIL'}")
    print("=" * 72)

    logf.close()


if __name__ == "__main__":
    main()
