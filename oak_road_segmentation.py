#!/usr/bin/env python3
"""在 OAK-D（RVC2）端运行 Road Segmentation ADAS，按 Q 或 Esc 退出。
"""
#官方的roadseg

import argparse
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import cv2
import depthai as dai
import numpy as np


NN_SIZE = (896, 512)
OUTPUT_LAYER = "L0317_ReWeight_SoftMax"
CLASS_COLORS = np.array(
    [[0, 0, 0], [0, 255, 0], [255, 0, 0], [0, 0, 255]],
    dtype=np.uint8,
)  # BGR，依次为背景、道路、路缘、标线。
DEFAULT_BLOB = (
    Path.home() / ".cache" / "blobconverter"
    / "road-segmentation-adas-0001_openvino_2021.4_6shave.blob"
)
WINDOW_NAME = "OAK Road Segmentation"


def create_sync(pipeline):
    sync = pipeline.create(dai.node.Sync)
    sync.setRunOnHost(True)
    # 推理结果和输入帧共享采集时间戳。SDK 要求时间差严格小于同步阈值。
    sync.setSyncThreshold(timedelta(microseconds=1))
    sync.setSyncAttempts(-1)
    return sync


def render_prediction(group, fps):
    frame = group["frame"].getCvFrame()
    scores = group["prediction"].getTensor(OUTPUT_LAYER, dai.TensorInfo.StorageOrder.CHW)
    labels = np.argmax(scores, axis=0)
    colors = CLASS_COLORS[labels]
    preview = cv2.addWeighted(frame, 1.0, colors, 0.2, 0)
    cv2.putText(preview, f"FPS {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return preview


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blob", type=Path, default=DEFAULT_BLOB,
                        help="预编译的 road-segmentation-adas-0001 .blob 路径，默认使用本机缓存")
    args = parser.parse_args(argv)
    if dai.__version__.split(".", 1)[0] != "3":
        parser.error(f"需要 DepthAI v3，当前版本为 {dai.__version__}")
    blob_path = args.blob.expanduser()
    if not blob_path.is_file():
        parser.error(f"未找到模型 {blob_path}，请通过 --blob 指定已有的 RVC2 .blob 文件")
    blob = dai.OpenVINO.Blob(blob_path)
    if not dai.Device.getAllAvailableDevices():
        parser.exit(1, "DepthAI 未发现可用的 OAK，请检查相机连接或占用状态。\n")

    with dai.Pipeline() as pipeline:
        pipeline.setOpenVINOVersion(blob.version)
        camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        camera_out = camera.requestOutput(NN_SIZE, type=dai.ImgFrame.Type.BGR888p)

        network = pipeline.create(dai.node.NeuralNetwork)
        network.setBlob(blob)
        network.input.setBlocking(False)
        network.input.setMaxSize(1)
        camera_out.link(network.input)

        sync = create_sync(pipeline)
        network.passthrough.link(sync.inputs["frame"])
        network.out.link(sync.inputs["prediction"])
        queue = sync.out.createOutputQueue(maxSize=1, blocking=False)

        pipeline.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        displayed = 0
        fps = 0.0
        last_report = perf_counter()
        try:
            while pipeline.isRunning():
                group = queue.tryGet()
                if group is not None:
                    displayed += 1
                    now = perf_counter()
                    elapsed = now - last_report
                    if elapsed >= 1.0:
                        fps = displayed / elapsed
                        displayed = 0
                        last_report = now
                    cv2.imshow(WINDOW_NAME, render_prediction(group, fps))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
