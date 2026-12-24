
import cv2
import depthai as dai
import time
from datetime import timedelta
FPS = 25.0
RGB_SIZE = (1280, 960)
MONO_SIZE = (640, 400)

RGB_SOCKET = dai.CameraBoardSocket.CAM_A
LEFT_SOCKET = dai.CameraBoardSocket.CAM_B
RIGHT_SOCKET = dai.CameraBoardSocket.CAM_C

class FPSCounter:
    def __init__(self):
        self.frameTimes = []

    def tick(self):
        now = time.perf_counter()
        self.frameTimes.append(now)
        self.frameTimes = self.frameTimes[-10:]

    def getFps(self):
        if len(self.frameTimes) <= 1:
            return 0
        return (len(self.frameTimes) - 1) / (self.frameTimes[-1] - self.frameTimes[0])

pipeline = dai.Pipeline()

device = pipeline.getDefaultDevice()
platform = device.getPlatform()

# Define sources and outputs
camRgb = pipeline.create(dai.node.Camera).build(RGB_SOCKET)
left = pipeline.create(dai.node.Camera).build(LEFT_SOCKET)
right = pipeline.create(dai.node.Camera).build(RIGHT_SOCKET)
stereo = pipeline.create(dai.node.StereoDepth)
sync = pipeline.create(dai.node.Sync)
if platform == dai.Platform.RVC4:
    align = pipeline.create(dai.node.ImageAlign)

if platform == dai.Platform.RVC2:
    # The RVC2 hardware median filter needs 3-bit subpixel and standard disparity.
    stereo.setExtendedDisparity(False)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(3)
    stereo.initialConfig.setMedianFilter(dai.StereoDepthConfig.MedianFilter.KERNEL_7x7)
    
    # 正确获取斑点滤波对象
    speckle = stereo.initialConfig.postProcessing.speckleFilter
    speckle.enable = True
    speckle.speckleRange = 50     #调小（比如 20 或 25）：能更好地保留小物体的细节
    speckle.differenceThreshold = 2  # 默认的 2 是官方权衡了“去噪”和“保留细节”后的最佳平衡点，通常不需要改。如果你觉得去噪不够，可以试着改成 1；如果觉得物体边缘太碎，可以改成 3。
else:
    stereo.setExtendedDisparity(True)
sync.setSyncThreshold(timedelta(seconds=1/(2*FPS)))

rgbOut = camRgb.requestOutput(size=RGB_SIZE, type=dai.ImgFrame.Type.NV12, fps=FPS, enableUndistortion=True)
leftOut = left.requestOutput(size=MONO_SIZE, fps=FPS)
rightOut = right.requestOutput(size=MONO_SIZE, fps=FPS)

# Linking
rgbOut.link(sync.inputs["rgb"])
leftOut.link(stereo.left)
rightOut.link(stereo.right)
if platform == dai.Platform.RVC4:
    stereo.depth.link(align.input)
    rgbOut.link(align.inputAlignTo)
    align.outputAligned.link(sync.inputs["depth_aligned"])
else:
    stereo.depth.link(sync.inputs["depth_aligned"])
    rgbOut.link(stereo.inputAlignTo)

queue = sync.out.createOutputQueue()

with pipeline:
    pipeline.start()

    window_name = "RGB-Depth Overlay"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)
    trackbar_name = "RGB Weight %"
    cv2.createTrackbar(trackbar_name, window_name, 40, 100, lambda _position: None)

    fps_counter = FPSCounter()
    first_frame = True
    while pipeline.isRunning():
        group = queue.get()
        fps_counter.tick()
        frame_rgb = group["rgb"]
        frame_depth = group["depth_aligned"]

        if first_frame:
            rgb_sensor = next(
                camera for camera in device.getConnectedCameraFeatures() if camera.socket == RGB_SOCKET
            )
            rgb_transform = frame_rgb.getTransformation()
            source_width, source_height = rgb_transform.getSourceSize()
            decimation = stereo.initialConfig.postProcessing.decimationFilter.decimationFactor
            depth_width, depth_height = (dimension // decimation for dimension in MONO_SIZE)

            print("RGB-D geometry (width x height)")
            print(f"  RGB sensor native/max ({rgb_sensor.sensorName}): {rgb_sensor.width} x {rgb_sensor.height}")
            print(f"  RGB source frame: {source_width} x {source_height}")
            print(f"  RGB output: {frame_rgb.getWidth()} x {frame_rgb.getHeight()}")
            print(f"  Depth before RGB alignment (configured): {depth_width} x {depth_height}")
            print(f"  Depth aligned to RGB: {frame_depth.getWidth()} x {frame_depth.getHeight()}")
            for label, matrix in (
                ("K: RGB source frame (pixels)", rgb_transform.getSourceIntrinsicMatrix()),
                ("K: RGB output and RGB-aligned depth (pixels)", rgb_transform.getIntrinsicMatrix()),
            ):
                print(f"  {label}")
                for row in matrix:
                    print("    [" + ", ".join(f"{value:.6f}" for value in row) + "]")
            print(flush=True)
            first_frame = False

        rgb_image = frame_rgb.getCvFrame()
        depth_image = dai.utility.colorizeDepthFrame(frame_depth).getCvFrame()
        rgb_weight = cv2.getTrackbarPos(trackbar_name, window_name) / 100.0
        overlay = cv2.addWeighted(rgb_image, rgb_weight, depth_image, 1.0 - rgb_weight, 0)
        cv2.putText(
            overlay, f"FPS: {fps_counter.getFps():.2f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow(window_name, overlay)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cv2.destroyWindow(window_name)
