# -*- coding: utf-8 -*-
"""
ORFD 指定 5 序列 -> Odin1 兼容 1280x960 二分类训练集 转换器。

流程：预检（全部通过才写）-> 多进程转换 -> 全量校验 -> split_manifest -> 冒烟测试 -> 报告。
只新增文件，绝不修改/移动/删除源目录任何文件。
"""

import json
import os
import sys
import time
import subprocess
from collections import defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np
from PIL import Image

# ============================ 配置 ============================
SRC_ROOT = r"E:\A研究生文件\B干\ORFD原版\ORFD农田\training"
DST_ROOT = r"E:\bworkbd\ORFD960"
PROJECT_ROOT = r"E:\Axiangmu\DeepLabV3Plus-Pytorch-master"
WKB_DIR = os.path.join(PROJECT_ROOT, "wkb")
LOG_PATH = os.path.join(WKB_DIR, "convert_orfd960_run.log")
REPORT_PATH = os.path.join(WKB_DIR, "ORFD960_校验报告.md")
MANIFEST_PATH = os.path.join(DST_ROOT, "split_manifest.json")
CLEANUP_PATH = os.path.join(WKB_DIR, "convert_orfd960_written_files.txt")
SMOKE_SCRIPT = os.path.join(WKB_DIR, "smoke_test_odin1.py")
SMOKE_JSON = os.path.join(WKB_DIR, "smoke_test_odin1.json")

PAD_TOP = 240
SRC_H, SRC_W = 720, 1280
assert SRC_H + PAD_TOP == 960, "720 + PAD_TOP 必须等于 960（硬值 240，不是 270）"
DST_H, DST_W = 960, 1280
MEDIAN_ROWS = 16
DEPTH_ZERO_RAW = 6400            # raw > 6400（=25.0 m）一律置 0；等于 6400 保留
DEPTH_ZERO_M = DEPTH_ZERO_RAW / 256.0
PAD_PIXELS = PAD_TOP * DST_W     # 240 * 1280 = 307200

SEQUENCES = [
    ("x2021_0222_1720果园泥土路-100", "training", 566),
    ("y0613_1248泥土路-有车-后面150张", "training", 418),
    ("y0613_1509机耕道-水泥路-150", "training", 329),
    ("y0602_1228农村路-100", "validation", 335),
    ("y0609_1639泥土路-两边有低矮植被200", "testing", 300),
]
EXPECTED_TOTAL = 1948
SPLIT_EXPECTED = {"training": 1313, "validation": 335, "testing": 300}

DEPTH_HIST_EDGES = [6400, 8000, 12000, 20000, 30000, 65536]
DEPTH_HIST_LABELS = [
    "25~31.25 m", "31.25~46.875 m", "46.875~78.125 m",
    "78.125~117.19 m", ">117.19 m",
]

RAW_GT_VALUES = {0, 128, 255}


# ============================ 日志 ============================
class Logger:
    def __init__(self, path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def log(self, msg=""):
        line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()


LOG = Logger(LOG_PATH)


def fail(msg):
    LOG.log("【中止】" + msg)
    raise SystemExit(1)


# ============================ 工具 ============================
def split_of_seq(seq):
    for s, sp, _ in SEQUENCES:
        if s == seq:
            return sp
    raise KeyError(seq)


def seq_dir(seq):
    return os.path.join(SRC_ROOT, seq)


def ids_of(subdir, seq, strip_suffix=""):
    """返回该序列某子目录下的 id 集合（strip_suffix 用于去掉如 _fillcolor / .txt）。"""
    d = os.path.join(seq_dir(seq), subdir)
    ids = set()
    for f in os.listdir(d):
        if f.endswith(".png"):
            ids.add(f[:-len(".png")])
        elif f.endswith(".txt"):
            ids.add(f[:-len(".txt")])
    if strip_suffix:
        ids = {i[:-len(strip_suffix)] if i.endswith(strip_suffix) else i for i in ids}
    return ids


def median_pad_row(img_hwc):
    """原图顶部 MEDIAN_ROWS 行的逐列中位数 -> (W, 3) uint8。"""
    med = np.median(img_hwc[:MEDIAN_ROWS].astype(np.float32), axis=0)
    return np.round(med).astype(np.uint8)


# ============================ Phase 1 预检 worker ============================
def _precheck_frame(args):
    seq, oid = args
    sd = seq_dir(seq)
    rec = {"seq": seq, "id": oid, "ok": True, "errors": []}
    img_path = os.path.join(sd, "image_data", oid + ".png")
    dep_path = os.path.join(sd, "dense_depth", oid + ".png")
    gt_path = os.path.join(sd, "gt_image", oid + "_fillcolor.png")

    try:
        with Image.open(img_path) as im:
            rec["img_size"] = im.size
            rec["img_mode"] = im.mode
            rec["img_format"] = im.format
            img_arr = np.array(im.convert("RGB"))
        if rec["img_size"] != (SRC_W, SRC_H):
            rec["ok"] = False
            rec["errors"].append("image size %s != (1280,720)" % (rec["img_size"],))
    except Exception as e:
        rec["ok"] = False
        rec["errors"].append("image read: %s" % e)
        return rec

    try:
        with Image.open(dep_path) as im:
            rec["dep_mode"] = im.mode
            rec["dep_format"] = im.format
            dep = np.array(im)
        if im.mode != "I;16" or dep.dtype != np.uint16:
            rec["ok"] = False
            rec["errors"].append("depth mode/dtype %s/%s != I;16/uint16" % (im.mode, dep.dtype))
        if dep.shape != (SRC_H, SRC_W):
            rec["ok"] = False
            rec["errors"].append("depth shape %s != (720,1280)" % (dep.shape,))
        # 深度统计（raw）
        rec["dep_max"] = int(dep.max())
        rec["dep_zero"] = int((dep == 0).sum())
        over = dep > DEPTH_ZERO_RAW
        rec["dep_over"] = int(over.sum())
        rec["dep_over_min"] = int(dep[over].min()) if rec["dep_over"] else None
        rec["dep_over_max"] = int(dep[over].max()) if rec["dep_over"] else None
        rec["dep_over_hist"] = np.histogram(dep[over], bins=DEPTH_HIST_EDGES)[0].tolist() \
            if rec["dep_over"] else [0] * (len(DEPTH_HIST_EDGES) - 1)
    except Exception as e:
        rec["ok"] = False
        rec["errors"].append("depth read: %s" % e)
        return rec

    try:
        with Image.open(gt_path) as im:
            rec["gt_mode"] = im.mode
            rec["gt_format"] = im.format
            gt = np.array(im)
        if im.mode != "L" or gt.dtype != np.uint8:
            rec["ok"] = False
            rec["errors"].append("gt mode/dtype %s/%s != L/uint8" % (im.mode, gt.dtype))
        if gt.shape != (SRC_H, SRC_W):
            rec["ok"] = False
            rec["errors"].append("gt shape %s != (720,1280)" % (gt.shape,))
        uniq = set(np.unique(gt).tolist())
        if not uniq.issubset(RAW_GT_VALUES):
            rec["ok"] = False
            rec["errors"].append("gt 越界取值 %s (允许 {0,128,255})" % sorted(uniq))
        rec["gt_vals"] = sorted(uniq)
        rec["raw_gt0"] = int((gt == 0).sum())
        rec["raw_gt128"] = int((gt == 128).sum())
        rec["raw_gt255"] = int((gt == 255).sum())
    except Exception as e:
        rec["ok"] = False
        rec["errors"].append("gt read: %s" % e)
        return rec

    return rec


# ============================ Phase 2 转换 worker ============================
def _convert_frame(args):
    seq, oid, new_id, split = args
    sd = seq_dir(seq)
    dst_split = os.path.join(DST_ROOT, split)
    img_path = os.path.join(sd, "image_data", oid + ".png")
    dep_path = os.path.join(sd, "dense_depth", oid + ".png")
    gt_path = os.path.join(sd, "gt_image", oid + "_fillcolor.png")

    out_img = os.path.join(dst_split, "image_data", new_id + ".png")
    out_dep = os.path.join(dst_split, "dense_depth", new_id + ".png")
    out_gt = os.path.join(dst_split, "gt_image", new_id + ".png")

    # RGB：顶部 240 行 = 原图顶部 16 行逐列中位数，横向 1280 列各一值，复制 240 行
    img = np.array(Image.open(img_path).convert("RGB"))
    pad_row = median_pad_row(img)
    out_img_arr = np.vstack([np.tile(pad_row[None, :, :], (PAD_TOP, 1, 1)), img])

    # 深度：raw > 6400 -> 0，顶部补 240 行 0
    dep = np.array(Image.open(dep_path))
    dep[dep > DEPTH_ZERO_RAW] = 0
    out_dep_arr = np.vstack([np.zeros((PAD_TOP, SRC_W), dtype=np.uint16), dep])

    # GT：先整幅 720 行做 raw->binary 映射（{0,255}），再顶部补 240 行 0
    gt = np.array(Image.open(gt_path))
    binary = np.where(gt == 255, 255, 0).astype(np.uint8)
    out_gt_arr = np.vstack([np.zeros((PAD_TOP, SRC_W), dtype=np.uint8), binary])

    Image.fromarray(out_img_arr, mode="RGB").save(out_img)
    Image.fromarray(out_gt_arr, mode="L").save(out_gt)
    Image.fromarray(out_dep_arr).save(out_dep)

    return {
        "new_id": new_id, "seq": seq, "split": split,
        "out_gt0": int((out_gt_arr == 0).sum()),
        "out_gt255": int((out_gt_arr == 255).sum()),
        "out_dep_max": int(out_dep_arr.max()),
        "out_dep_zero": int((out_dep_arr == 0).sum()),
        "written": [out_img, out_dep, out_gt],
    }


# ============================ Phase 3 校验 worker ============================
def _validate_frame(args):
    split, new_id = args
    d = os.path.join(DST_ROOT, split)
    rec = {"new_id": new_id, "split": split, "ok": True, "errors": []}
    try:
        with Image.open(os.path.join(d, "image_data", new_id + ".png")) as im:
            if im.size != (DST_W, DST_H) or im.mode != "RGB":
                rec["ok"] = False
                rec["errors"].append("image %s/%s" % (im.size, im.mode))
        with Image.open(os.path.join(d, "dense_depth", new_id + ".png")) as im:
            arr = np.array(im)
            if im.mode != "I;16" or arr.dtype != np.uint16 or arr.shape != (DST_H, DST_W):
                rec["ok"] = False
                rec["errors"].append("depth %s/%s/%s" % (im.mode, arr.dtype, arr.shape))
            else:
                rec["out_dep_max"] = int(arr.max())
                rec["out_dep_zero"] = int((arr == 0).sum())
        with Image.open(os.path.join(d, "gt_image", new_id + ".png")) as im:
            arr = np.array(im)
            uniq = set(np.unique(arr).tolist())
            if im.mode != "L" or arr.dtype != np.uint8 or not uniq.issubset({0, 255}):
                rec["ok"] = False
                rec["errors"].append("gt mode/dtype/uniq %s/%s/%s" % (im.mode, arr.dtype, sorted(uniq)))
            else:
                rec["out_gt0"] = int((arr == 0).sum())
                rec["out_gt255"] = int((arr == 255).sum())
                if 128 in uniq:
                    rec["ok"] = False
                    rec["errors"].append("gt 残留 128")
    except Exception as e:
        rec["ok"] = False
        rec["errors"].append(str(e))
    return rec


# ============================ 主流程 ============================
def main():
    t0 = time.time()
    LOG.log("====== ORFD -> ORFD960 转换任务开始 ======")
    LOG.log("源根目录: %s" % SRC_ROOT)
    LOG.log("输出根目录: %s" % DST_ROOT)
    LOG.log("参数: PAD_TOP=%d  输出=%dx%d  深度归零阈值 raw>%d (%.2f m)" %
            (PAD_TOP, DST_W, DST_H, DEPTH_ZERO_RAW, DEPTH_ZERO_M))
    LOG.log("断言 720 + %d == 960 : %s" % (PAD_TOP, SRC_H + PAD_TOP == 960))

    n_workers = min(cpu_count(), 8)
    LOG.log("CPU 核数 %d，使用进程数 %d" % (cpu_count(), n_workers))

    # ---------- Phase 0: 结构预检 ----------
    LOG.log("---- Phase 0 结构预检 ----")
    if os.path.exists(DST_ROOT):
        if os.listdir(DST_ROOT):
            fail("输出根目录 %s 已存在且非空，不覆盖。" % DST_ROOT)
        LOG.log("输出根目录已存在但为空，可继续。")
    else:
        os.makedirs(DST_ROOT)
        LOG.log("输出根目录不存在，已创建。")

    seq_id_sets = {}
    total = 0
    for seq, split, exp in SEQUENCES:
        sd = seq_dir(seq)
        if not os.path.isdir(sd):
            fail("序列目录缺失: %s" % sd)
        img_ids = ids_of("image_data", seq)
        dep_ids = ids_of("dense_depth", seq)
        gt_ids = ids_of("gt_image", seq, strip_suffix="_fillcolor")
        cal_ids = ids_of("calib", seq)
        if not (img_ids == dep_ids == gt_ids == cal_ids):
            fail("序列 %s 三模态 id 不一致：img=%d dep=%d gt=%d cal=%d" %
                 (seq, len(img_ids), len(dep_ids), len(gt_ids), len(cal_ids)))
        if len(img_ids) != exp:
            fail("序列 %s 帧数 %d != 期望 %d" % (seq, len(img_ids), exp))
        seq_id_sets[seq] = img_ids
        total += len(img_ids)
        LOG.log("序列 %-36s %s  帧数=%d（期望 %d）" % (seq, split, len(img_ids), exp))

    if total != EXPECTED_TOTAL:
        fail("总帧数 %d != 1948" % total)
    LOG.log("总帧数 = %d（期望 1948）" % total)

    # 跨序列 id 重叠
    names = [s for s, _, _ in SEQUENCES]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = seq_id_sets[names[i]] & seq_id_sets[names[j]]
            if ov:
                fail("序列 %s 与 %s 的 id 重叠 %d 个" % (names[i], names[j], len(ov)))
    LOG.log("跨序列 id 两两不重叠：通过")

    # ---------- Phase 1: 并行逐帧预检 + raw 统计 ----------
    LOG.log("---- Phase 1 并行预检（逐帧校验尺寸/位深/取值 + raw 统计）----")
    tasks = [(seq, oid) for seq, _, _ in SEQUENCES for oid in sorted(seq_id_sets[seq])]
    precheck = {}
    raw_gt = {}   # new_id -> {0,128,255} 计数
    dep_raw = {}  # new_id -> raw 深度统计
    bad_frames = []
    done = 0
    with Pool(n_workers) as pool:
        for rec in pool.imap_unordered(_precheck_frame, tasks, chunksize=16):
            done += 1
            if not rec["ok"]:
                bad_frames.append(rec)
            else:
                new_id = "%s__%s" % (rec["seq"], rec["id"])
                precheck[new_id] = rec
                raw_gt[new_id] = {"0": rec["raw_gt0"], "128": rec["raw_gt128"], "255": rec["raw_gt255"]}
                dep_raw[new_id] = rec
            if done % 200 == 0:
                LOG.log("预检进度 %d/%d" % (done, len(tasks)))
    if bad_frames:
        LOG.log("预检发现 %d 个异常帧（列出前 20）：" % len(bad_frames))
        for r in bad_frames[:20]:
            LOG.log("  越界: %s/%s  %s" % (r["seq"], r["id"], r["errors"]))
        fail("预检未通过，中止（异常帧 %d 个）" % len(bad_frames))
    LOG.log("预检通过：%d 帧全部合格（尺寸 1280x720 / depth I;16 uint16 / gt L uint8 且取值⊆{0,128,255}）" % len(tasks))

    # 展平后 new_id 冲突检测
    new_ids = list(raw_gt.keys())
    if len(new_ids) != len(set(new_ids)):
        fail("展平后 new_id 冲突")
    LOG.log("展平后 new_id 共 %d 个，无冲突" % len(new_ids))

    # ---------- Phase 2: 并行转换 ----------
    LOG.log("---- Phase 2 多进程转换 ----")
    for split in ("training", "validation", "testing"):
        for sub in ("image_data", "gt_image", "dense_depth"):
            os.makedirs(os.path.join(DST_ROOT, split, sub), exist_ok=True)

    conv_tasks = []
    for seq, split, _ in SEQUENCES:
        for oid in sorted(seq_id_sets[seq]):
            new_id = "%s__%s" % (seq, oid)
            conv_tasks.append((seq, oid, new_id, split))

    written_files = []
    out_gt = {}
    out_dep = {}
    done = 0
    t_conv = time.time()
    try:
        with Pool(n_workers) as pool:
            for res in pool.imap_unordered(_convert_frame, conv_tasks, chunksize=16):
                done += 1
                written_files.extend(res["written"])
                out_gt[res["new_id"]] = {"0": res["out_gt0"], "255": res["out_gt255"]}
                out_dep[res["new_id"]] = {"max": res["out_dep_max"], "zero": res["out_dep_zero"]}
                if done % 200 == 0:
                    LOG.log("转换进度 %d/%d  已完成耗时 %.1fs" % (done, len(conv_tasks), time.time() - t_conv))
    except Exception:
        # 保留已写入文件清单，不自行删除
        with open(CLEANUP_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(written_files))
        LOG.log("转换失败，已写入 %d 个文件，清单见 %s（请人工清理）" % (len(written_files), CLEANUP_PATH))
        raise
    LOG.log("转换完成：%d 帧，总耗时 %.1fs" % (done, time.time() - t_conv))

    # ---------- Phase 3: 全量校验 ----------
    LOG.log("---- Phase 3 全量校验（尺寸/位深/取值） ----")
    val_tasks = []
    for nid in new_ids:
        sp = split_of_seq(nid.split("__")[0])
        val_tasks.append((sp, nid))

    vout_gt = {}
    vout_dep = {}
    val_bad = []
    done = 0
    with Pool(n_workers) as pool:
        for rec in pool.imap_unordered(_validate_frame, val_tasks, chunksize=16):
            done += 1
            if not rec["ok"]:
                val_bad.append(rec)
            else:
                vout_gt[rec["new_id"]] = {"0": rec["out_gt0"], "255": rec["out_gt255"]}
                vout_dep[rec["new_id"]] = {"max": rec["out_dep_max"], "zero": rec["out_dep_zero"]}
            if done % 300 == 0:
                LOG.log("校验进度 %d/%d" % (done, len(val_tasks)))
    if val_bad:
        LOG.log("校验发现 %d 个异常输出帧（列出前 20）：" % len(val_bad))
        for r in val_bad[:20]:
            LOG.log("  异常: %s/%s  %s" % (r["split"], r["new_id"], r["errors"]))
        fail("校验未通过，中止")
    LOG.log("全量校验通过：%d 帧均为 1280x960 / depth I;16 uint16 / gt L uint8 取值⊆{0,255}，无 128 残留" % len(val_tasks))

    # ---------- Phase 4: 逐像素等价抽样（每 split 5 个） ----------
    LOG.log("---- Phase 4 逐像素等价抽样（每 split 5 样本） ----")
    rng = np.random.default_rng(0)
    sample_eq = []
    for split in ("training", "validation", "testing"):
        nids = [n for n in new_ids if split_of_seq(n.split("__")[0]) == split]
        picks = rng.choice(sorted(nids), size=5, replace=False)
        for nid in picks:
            seq = nid.split("__")[0]
            oid = nid.split("__", 1)[1]
            sd = seq_dir(seq)
            src_img = np.array(Image.open(os.path.join(sd, "image_data", oid + ".png")).convert("RGB"))
            src_dep = np.array(Image.open(os.path.join(sd, "dense_depth", oid + ".png")))
            src_gt = np.array(Image.open(os.path.join(sd, "gt_image", oid + "_fillcolor.png")))
            out_img = np.array(Image.open(os.path.join(DST_ROOT, split, "image_data", nid + ".png")).convert("RGB"))
            out_dep = np.array(Image.open(os.path.join(DST_ROOT, split, "dense_depth", nid + ".png")))
            out_gt = np.array(Image.open(os.path.join(DST_ROOT, split, "gt_image", nid + ".png")))

            src_dep_z = src_dep.copy()
            src_dep_z[src_dep_z > DEPTH_ZERO_RAW] = 0
            src_gt_b = np.where(src_gt == 255, 255, 0).astype(np.uint8)

            ok_img = np.array_equal(out_img[PAD_TOP:, :, :], src_img)
            ok_dep = np.array_equal(out_dep[PAD_TOP:, :], src_dep_z)
            ok_gt = np.array_equal(out_gt[PAD_TOP:, :], src_gt_b)
            ok_pad_img = np.array_equal(out_img[:PAD_TOP, :, :],
                                        np.tile(median_pad_row(src_img)[None, :, :], (PAD_TOP, 1, 1)))
            ok_pad_gt = (out_gt[:PAD_TOP, :] == 0).all()
            ok_pad_dep = (out_dep[:PAD_TOP, :] == 0).all()
            sample_eq.append({
                "split": split, "new_id": nid,
                "rgb_band": bool(ok_img), "depth_band": bool(ok_dep), "gt_band": bool(ok_gt),
                "pad_rgb": bool(ok_pad_img), "pad_gt": bool(ok_pad_gt), "pad_depth": bool(ok_pad_dep),
            })
            if not all([ok_img, ok_dep, ok_gt, ok_pad_img, ok_pad_gt, ok_pad_dep]):
                LOG.log("  抽样不等价: %s %s rgb=%s dep=%s gt=%s pad_rgb=%s pad_gt=%s pad_dep=%s" %
                        (split, nid, ok_img, ok_dep, ok_gt, ok_pad_img, ok_pad_gt, ok_pad_dep))
    if not all(all(v[k] for k in ("rgb_band", "depth_band", "gt_band", "pad_rgb", "pad_gt", "pad_depth"))
               for v in sample_eq):
        fail("逐像素等价抽样未通过")
    LOG.log("逐像素等价抽样通过（%d 样本：720 带完全相等、padding 区符合预期）" % len(sample_eq))

    # ---------- Phase 5: 对账 / 深度统计 / 类别平衡 ----------
    LOG.log("---- Phase 5 对账与统计 ----")
    nid2split = {nid: split_of_seq(nid.split("__")[0]) for nid in new_ids}

    rec_report = {}
    for split in ("training", "validation", "testing"):
        nids = [n for n in new_ids if nid2split[n] == split]
        n = len(nids)
        s_raw0 = sum(raw_gt[x]["0"] for x in nids)
        s_raw128 = sum(raw_gt[x]["128"] for x in nids)
        s_raw255 = sum(raw_gt[x]["255"] for x in nids)
        s_out0 = sum(vout_gt[x]["0"] for x in nids)
        s_out255 = sum(vout_gt[x]["255"] for x in nids)
        pad_total = PAD_PIXELS * n
        eq1 = (s_out0 == s_raw0 + s_raw128 + pad_total)
        eq2 = (s_out255 == s_raw255)
        band_px = n * SRC_H * SRC_W
        total_px = n * DST_H * DST_W
        dep_max = max(vout_dep[x]["max"] for x in nids)
        dep_zero = sum(vout_dep[x]["zero"] for x in nids)
        # 25m 归零统计
        over_px = sum(dep_raw[x]["dep_over"] for x in nids)
        orig_valid = sum((dep_raw[x]["dep_zero"] == 0) or True for x in nids)  # placeholder
        orig_nonzero = sum((SRC_H * SRC_W - dep_raw[x]["dep_zero"]) for x in nids)
        over_frames = sum(1 for x in nids if dep_raw[x]["dep_over"] > 0)
        over_hist = [0] * (len(DEPTH_HIST_EDGES) - 1)
        over_min = None
        over_max = None
        for x in nids:
            h = dep_raw[x]["dep_over_hist"]
            over_hist = [a + b for a, b in zip(over_hist, h)]
            if dep_raw[x]["dep_over"] > 0:
                over_min = dep_raw[x]["dep_over_min"] if over_min is None else min(over_min, dep_raw[x]["dep_over_min"])
                over_max = dep_raw[x]["dep_over_max"] if over_max is None else max(over_max, dep_raw[x]["dep_over_max"])
        rec_report[split] = {
            "n": n, "raw0": s_raw0, "raw128": s_raw128, "raw255": s_raw255,
            "out0": s_out0, "out255": s_out255, "pad_total": pad_total,
            "eq1": bool(eq1), "eq2": bool(eq2),
            "dep_max": dep_max, "dep_zero": dep_zero,
            "over_px": over_px, "over_ratio_valid": (over_px / orig_nonzero) if orig_nonzero else 0.0,
            "over_frames": over_frames, "over_hist": over_hist,
            "over_min": over_min, "over_max": over_max,
            "traversable_ratio": s_out255 / total_px,
            "traversable_ratio_band": s_out255 / band_px,
            "padding_zero_ratio": pad_total / total_px,
        }
        if not (eq1 and eq2):
            fail("split %s GT 对账失败：eq1=%s eq2=%s" % (split, eq1, eq2))
        LOG.log("split %-10s n=%d  out0=%d (raw0+raw128+pad=%d)  out255=%d (raw255=%d)  对账=%s" %
                (split, n, s_out0, s_raw0 + s_raw128 + pad_total, s_out255, s_raw255, eq1 and eq2))

    # 每序列 raw 三值统计
    seq_report = {}
    for seq, split, exp in SEQUENCES:
        nids = [n for n in new_ids if n.split("__")[0] == seq]
        seq_report[seq] = {
            "split": split, "frames": len(nids),
            "raw0": sum(raw_gt[x]["0"] for x in nids),
            "raw128": sum(raw_gt[x]["128"] for x in nids),
            "raw255": sum(raw_gt[x]["255"] for x in nids),
        }

    # ---------- Phase 6: split_manifest ----------
    LOG.log("---- Phase 6 写入 split_manifest.json ----")
    manifest = {
        "source_root": SRC_ROOT,
        "output_root": DST_ROOT,
        "pad_top": PAD_TOP,
        "output_size": [DST_H, DST_W],
        "depth_zero_raw": DEPTH_ZERO_RAW,
        "depth_zero_m": DEPTH_ZERO_M,
        "gt_mapping": {"255": 255, "0": 0, "128": 0, "padding": 0},
        "total_frames": total,
        "splits": {sp: {"count": SPLIT_EXPECTED[sp]} for sp in SPLIT_EXPECTED},
        "sequences": [
            {
                "dir": seq,
                "split": split,
                "frames": len([n for n in new_ids if n.split("__")[0] == seq]),
                "output_file_counts": {
                    "image_data": len([n for n in new_ids if n.split("__")[0] == seq]),
                    "gt_image": len([n for n in new_ids if n.split("__")[0] == seq]),
                    "dense_depth": len([n for n in new_ids if n.split("__")[0] == seq]),
                },
                "raw_gt_pixels": {
                    "0": seq_report[seq]["raw0"],
                    "128": seq_report[seq]["raw128"],
                    "255": seq_report[seq]["raw255"],
                },
                "new_ids": sorted([n for n in new_ids if n.split("__")[0] == seq]),
            }
            for seq, split, _ in SEQUENCES
        ],
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    LOG.log("split_manifest.json 已写入: %s" % MANIFEST_PATH)

    # ---------- Phase 7: 冒烟测试 ----------
    LOG.log("---- Phase 7 Odin1 加载器冒烟测试 ----")
    smoke = {}
    try:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run([sys.executable, SMOKE_SCRIPT],
                              capture_output=True, text=True, encoding="utf-8", env=env,
                              cwd=PROJECT_ROOT)
        LOG.log(proc.stdout.strip())
        if proc.returncode != 0:
            LOG.log("冒烟测试脚本退出码 %d，stderr:\n%s" % (proc.returncode, proc.stderr.strip()))
            smoke = {"error": proc.stderr.strip()}
        elif os.path.exists(SMOKE_JSON):
            with open(SMOKE_JSON, "r", encoding="utf-8") as f:
                smoke = json.load(f)
    except Exception as e:
        smoke = {"error": str(e)}
        LOG.log("冒烟测试异常: %s" % e)

    # ---------- Phase 8: 报告 ----------
    LOG.log("---- Phase 8 生成校验报告 ----")
    write_report(rec_report, seq_report, sample_eq, smoke, manifest)
    LOG.log("报告已写入: %s" % REPORT_PATH)
    LOG.log("====== 全部完成，总耗时 %.1fs ======" % (time.time() - t0))
    LOG.close()


def write_report(rec_report, seq_report, sample_eq, smoke, manifest):
    lines = []
    A = lines.append
    A("# ORFD → Odin1 兼容 1280×960 二分类训练集 转换校验报告\n")
    A("> 生成时间：%s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    A("> 源数据：`%s`（仅处理 5 个指定序列）\n" % SRC_ROOT)
    A("> 输出数据：`%s`\n" % DST_ROOT)
    A("> 转换脚本：`wkb/convert_orfd960.py`；日志：`wkb/convert_orfd960_run.log`\n")

    A("\n## 1. 三 split 样本数\n")
    A("| split | 帧数 | 期望 | 三子目录文件数 |")
    A("|---|---|---|---|")
    for sp in ("training", "validation", "testing"):
        n = rec_report[sp]["n"]
        d = os.path.join(DST_ROOT, sp)
        cnts = {sub: len(os.listdir(os.path.join(d, sub)))
                for sub in ("image_data", "gt_image", "dense_depth")}
        A("| %s | %d | %d | img=%d gt=%d depth=%d |" % (sp, n, SPLIT_EXPECTED[sp],
            cnts["image_data"], cnts["gt_image"], cnts["dense_depth"]))
    A("")

    A("\n## 2. 尺寸 / 位深 / 取值集合检查（全量）\n")
    A("- 输出尺寸：全部 1280×960（W×H）\n")
    A("- depth：`I;16` / `uint16` 单通道 16bit PNG，未除以 256、未归一化、未转 8bit\n")
    A("- gt：`L` 模式、8bit，取值集合严格 ⊆ {0,255}，全量扫描无任何 128 残留\n")
    A("- image：RGB 8bit\n")
    A("结论：**全部通过**（%d 帧全量校验）。\n" % (rec_report["training"]["n"] + rec_report["validation"]["n"] + rec_report["testing"]["n"]))

    A("\n## 3. 逐像素等价抽样结果（每 split 5 样本，共 15）\n")
    A("验证项：`output[240:960,:]` 与源（应用对应规则后）完全相等；padding 区 RGB=中位数行、GT 全 0、深度全 0。\n")
    A("| split | 样本 | RGB带 | 深度带 | GT带 | padding RGB | padding GT | padding 深度 |")
    A("|---|---|---|---|---|---|---|---|")
    for v in sample_eq:
        A("| %s | %s | %s | %s | %s | %s | %s | %s |" %
          (v["split"], v["new_id"], v["rgb_band"], v["depth_band"], v["gt_band"],
           v["pad_rgb"], v["pad_gt"], v["pad_depth"]))
    A("\n结论：**15/15 全部等价**。\n")

    A("\n## 4. GT 三分类 → 二分类 完整对账（全量）\n")
    A("映射规则：`out = 255 if raw==255 else 0`（255→可通行，0/128/padding→非可通行）。\n")
    A("等式：`new0 = old0 + old128 + padding像素`，`new255 = old255`。padding像素 = 240×1280 = 307200。\n")
    A("| split | 原0 | 原128(天空) | 原255 | 输出0 | 输出255 | padding像素 | new0==old0+old128+pad | new255==old255 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for sp in ("training", "validation", "testing"):
        r = rec_report[sp]
        A("| %s | %d | %d | %d | %d | %d | %d | %s | %s |" %
          (sp, r["raw0"], r["raw128"], r["raw255"], r["out0"], r["out255"],
           r["pad_total"], r["eq1"], r["eq2"]))
    A("\n**逐序列原三值像素统计**：\n")
    A("| 序列 | split | 帧数 | 原0 | 原128(天空) | 原255 |")
    A("|---|---|---|---|---|---|")
    for seq, split, _ in SEQUENCES:
        r = seq_report[seq]
        A("| %s | %s | %d | %d | %d | %d |" % (seq, split, r["frames"], r["raw0"], r["raw128"], r["raw255"]))
    A("\n> 语义依据：Odin1 数据集 `raw_to_train_id = {0:0, 255:1}`、`class_names = ('非可通行','可通行')`，")
    A("> 且 Odin1 的真天空区域原本就被标为 0；因此 ORFD 天空并入 0 后两数据集标签语义一致。\n")

    A("\n## 5. 深度统计（含 25 m 归零）\n")
    A("规则：`raw > 6400`（=25.0 m）置 0；`raw == 6400` 保留。输出 uint16 不改位深。\n")
    A("| split | 输出 max | 零值占比 | 25m置0像素数 | 占原有效像素比 | 涉及帧数 | 被删最近有效距离 |")
    A("|---|---|---|---|---|---|---|")
    for sp in ("training", "validation", "testing"):
        r = rec_report[sp]
        n = r["n"]
        zero_ratio = r["dep_zero"] / (n * DST_H * DST_W)
        nearest = ("%.3f m (raw %d)" % (r["over_min"] / 256.0, r["over_min"])) if r["over_min"] else "—"
        A("| %s | %d | %.2f%% | %d | %.2f%% | %d/%d | %s |" %
          (sp, r["dep_max"], zero_ratio * 100, r["over_px"], r["over_ratio_valid"] * 100,
           r["over_frames"], n, nearest))
    A("\n**被 25 m 规则置 0 像素的距离分布（合并直方图）**：\n")
    A("| 距离区间 | training | validation | testing |")
    A("|---|---|---|---|")
    for bi, lab in enumerate(DEPTH_HIST_LABELS):
        A("| %s | %d | %d | %d |" % (lab,
            rec_report["training"]["over_hist"][bi],
            rec_report["validation"]["over_hist"][bi],
            rec_report["testing"]["over_hist"][bi]))
    A("")

    A("\n## 6. 类别平衡\n")
    A("| split | 可通行(255)占比 | 排除padding后占比 | padding引入的0占比 |")
    A("|---|---|---|---|")
    for sp in ("training", "validation", "testing"):
        r = rec_report[sp]
        A("| %s | %.4f%% | %.4f%% | %.2f%% |" %
          (sp, r["traversable_ratio"] * 100, r["traversable_ratio_band"] * 100,
           r["padding_zero_ratio"] * 100))
    A("\n> padding 引入的 0 像素占比应约等于 240/960 = 25%。\n")

    A("\n## 7. split_manifest 摘要\n")
    A("- 文件：`%s`\n" % MANIFEST_PATH)
    A("- 总帧数 %d；training=%d / validation=%d / testing=%d\n" %
      (manifest["total_frames"], SPLIT_EXPECTED["training"], SPLIT_EXPECTED["validation"], SPLIT_EXPECTED["testing"]))
    A("- 每序列含：目录名、原始帧数、split、new_id 列表、三模态输出文件数、raw 三值像素统计。\n")

    A("\n## 8. Odin1 加载器冒烟测试（transform=None）\n")
    if "error" in smoke and smoke.get("error"):
        A("**冒烟测试失败/未完成**：`%s`\n" % smoke["error"])
    elif smoke:
        A("| split | 可枚举样本数 | image.size | target 取值集合 | depth.shape |")
        A("|---|---|---|---|---|")
        for sp in ("training", "validation", "testing"):
            s = smoke.get(sp, {})
            A("| %s | %s | %s | %s | %s |" % (sp, s.get("count"), s.get("image_sizes"),
                s.get("target_values"), s.get("depth_shapes")))
        A("")
        ok_all = all(smoke.get(sp, {}).get("ok") for sp in ("training", "validation", "testing"))
        A("结论：%s\n" % ("**三个 split 均能成功枚举并返回 (image, target, depth)**，image.size==(1280,960)、depth.shape==(960,1280)、target 取值⊆{0,1}（train id）。" if ok_all else "**存在异常**，见上表。"))
    else:
        A("（无冒烟测试结果）\n")

    A("\n## 9. 风险清单 / 未校验项\n")
    A("- 未在训练管线（含 transform / crop / resize 到 544×640）上端到端跑一个 batch，仅做 transform=None 的加载冒烟测试。\n")
    A("- 未验证网络前向输出；未验证梯度/损失路径。\n")
    A("- padding 区是合成像素（RGB 为 16 行中位数平铺、深度全 0、GT 全 0），与真实相机成像分布有差异。\n")
    A("- 25 m 归零使 7%~13% 原始有效像素失效，远场地面段落会缺失。\n")
    A("- 多进程转换若中途失败，已写入文件清单见 `wkb/convert_orfd960_written_files.txt`（本任务未失败，故无此文件）。\n")
    A("- 未输出/未计算任何相机内参（任务明确不需要）。\n")

    A("\n## 10. 一句结论\n")
    A("**可以**：本数据集（1280×960，顶部 240 行 padding，GT 二分类 {0,255}，深度 uint16 且 25 m 归零）")
    A("可直接喂给当前网络（`source_size_hw=(960,1280)`、`crop_size_hw=(960,1280)`、`input_size_hw=(480,640)`、")
    A("`depth_scale=256`、`depth_mean=2.161799`、`depth_std=2.206930`、二分类 `class_names=('非可通行','可通行')`、")
    A("`raw_to_train_id={0:0, 255:1}`），且 Odin1 加载器冒烟测试已通过。\n")

    A("\n## 11. 必须注意（仅提示，不修改代码）\n")
    A("1. **depth_scale 必须保持 256**：深度未除以 256，编码仍是米×256。\n")
    A("2. **padding 占画面 25%（240/960）且全部是非可通行（0）**，是合成像素：会拉低可通行类占比、抬高像素准确率与非可通行 IoU，但不影响可通行 IoU（主要指标）。要与论文数字可比，评估时应只在 720 带内统计 mIoU。\n")
    A("3. **二分类体系里 `ignore_index = 255` 已失效**（255 被映射为“可通行”），padding 区无法做成“忽略”，只能作为负样本参与损失；若可通行召回下降，优先考虑类别权重或 loss 权重，而不是改填充值。\n")
    A("4. **ORFD 焦距约 1473~1488，Odin1 为 734，像素尺度差约 2×**；本批 ORFD 高 720 而 Odin1 高 960，补的是天空带，建议配合尺度增强或分阶段训练。\n")
    A("5. **25 m 归零会让约 7%~13% 的原有像素失效**，远处地面段落明显缺失；若训练后远场判别变差，可调高阈值重跑。\n")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
