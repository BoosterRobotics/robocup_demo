"""Run YOLOv8 detection and segmentation with ONNX Runtime or TensorRT. Provide the boxes and masks interface
used by existing callers without requiring the Ultralytics wrapper.
"""

from __future__ import annotations

import ast
import json
import os
import cv2
import numpy as np
from pathlib import Path


# Results

class _SingleBox:
    """One box with the Ultralytics iteration interface."""
    __slots__ = ('xywh', 'cls', 'conf')

    def __init__(self, xywh_row: np.ndarray, cls_val: int, conf_val: float):
        self.xywh = xywh_row[np.newaxis]        # (1, 4)
        self.cls  = np.array([cls_val])          # (1,)
        self.conf = np.array([conf_val])         # (1,)


class BoxList:
    """Iterable collection of detection boxes."""
    def __init__(self, xywh: np.ndarray, cls: np.ndarray, conf: np.ndarray):
        self.xywh = xywh   # (N, 4)
        self.cls  = cls    # (N,)
        self.conf = conf   # (N,)

    def __iter__(self):
        for i in range(len(self.conf)):
            yield _SingleBox(self.xywh[i], int(self.cls[i]), float(self.conf[i]))

    def __len__(self):
        return len(self.conf)


class MaskList:
    """Mask contours."""
    def __init__(self, xy: list[np.ndarray]):
        self.xy = xy   # list of (M, 2) float32


class InferenceResult:
    def __init__(self, boxes: BoxList, masks: MaskList | None, names: dict[int, str]):
        self.boxes = boxes
        self.masks = masks
        self.names = names


# Preprocessing

def _letterbox(
    image: np.ndarray, size: tuple[int, int] = (640, 640)
) -> tuple[np.ndarray, float, int, int]:
    """Resize proportionally and center-pad. Return the (1, 3, H, W) blob, scale and horizontal and vertical
    padding.
    """
    h, w = image.shape[:2]
    scale = min(size[0] / h, size[1] / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = (size[0] - new_h) // 2
    pad_w = (size[1] - new_w) // 2
    canvas = cv2.copyMakeBorder(
        resized, pad_h, size[0] - new_h - pad_h,
        pad_w, size[1] - new_w - pad_w,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    # Produce contiguous NCHW directly; transposing HWC makes TensorRT's
    # subsequent ravel() allocate and copy the whole float image again.
    blob = cv2.dnn.blobFromImage(
        canvas, scalefactor=1.0 / 255.0, size=(size[1], size[0]),
        swapRB=False, crop=False, ddepth=cv2.CV_32F,
    )
    return blob, scale, pad_w, pad_h


# ── NMS ───────────────────────────────────────────────────────────────────────

def _nms(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> np.ndarray:
    """Suppress corner-format boxes using OpenCV's top-left/width/height API."""
    if len(boxes_xyxy) == 0:
        return np.array([], dtype=np.int32)
    boxes_xywh = boxes_xyxy.copy()
    boxes_xywh[:, 2:] -= boxes_xywh[:, :2]
    indices = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(), scores.tolist(), 0.0, iou_thr
    )
    return indices.flatten() if len(indices) > 0 else np.array([], dtype=np.int32)


# Detection postprocessing

def _decode_detect(
    raw: np.ndarray,
    conf_thr: float,
    num_classes: int,
    scale: float, pad_w: int, pad_h: int,
) -> BoxList:
    """Decode either YOLOv8 layout: (1, 4+nc, na) or (1, na, 4+nc)."""
    pred = raw[0]
    if pred.shape[0] < pred.shape[1]:   # (4+nc, na) → (na, 4+nc)
        pred = pred.T

    box_raw  = pred[:, :4]
    cls_scor = pred[:, 4:4 + num_classes]

    class_ids = cls_scor.argmax(axis=1)
    confs     = cls_scor.max(axis=1)

    keep = confs > conf_thr
    if not keep.any():
        return BoxList(np.zeros((0, 4), np.float32),
                       np.zeros(0, np.int32),
                       np.zeros(0, np.float32))

    box_raw   = box_raw[keep]
    class_ids = class_ids[keep]
    confs     = confs[keep]

    # Undo letterboxing to recover source image coordinates.
    cx = (box_raw[:, 0] - pad_w) / scale
    cy = (box_raw[:, 1] - pad_h) / scale
    w  = box_raw[:, 2] / scale
    h  = box_raw[:, 3] / scale

    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    idx = _nms(np.stack([x1, y1, x2, y2], axis=1), confs)

    return BoxList(
        xywh=np.stack([cx[idx], cy[idx], w[idx], h[idx]], axis=1).astype(np.float32),
        cls=class_ids[idx].astype(np.int32),
        conf=confs[idx].astype(np.float32),
    )


# Segmentation postprocessing

def _decode_segment(
    raw_det: np.ndarray,
    raw_proto: np.ndarray,
    conf_thr: float,
    num_classes: int,
    scale: float, pad_w: int, pad_h: int,
    orig_hw: tuple[int, int],
) -> tuple[BoxList, MaskList]:
    """Decode YOLOv8 detections (1, 4+nc+32, na) and prototypes (1, 32, mh, mw)."""
    pred = raw_det[0]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T   # → (na, 4+nc+32)

    box_raw   = pred[:, :4]
    cls_scor  = pred[:, 4:4 + num_classes]
    mask_coef = pred[:, 4 + num_classes:]   # (na, 32)

    class_ids = cls_scor.argmax(axis=1)
    confs     = cls_scor.max(axis=1)

    keep = confs > conf_thr
    if not keep.any():
        return (BoxList(np.zeros((0, 4), np.float32),
                        np.zeros(0, np.int32),
                        np.zeros(0, np.float32)),
                MaskList([]))

    box_raw   = box_raw[keep]
    class_ids = class_ids[keep]
    confs     = confs[keep]
    mask_coef = mask_coef[keep]

    cx = (box_raw[:, 0] - pad_w) / scale
    cy = (box_raw[:, 1] - pad_h) / scale
    w  = box_raw[:, 2] / scale
    h  = box_raw[:, 3] / scale

    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    idx = _nms(np.stack([x1, y1, x2, y2], axis=1), confs)

    # Decode masks.
    proto = raw_proto[0]                        # (32, mh, mw)
    mh, mw = proto.shape[1], proto.shape[2]
    proto_flat = proto.reshape(32, -1)          # (32, mh*mw)
    orig_h, orig_w = orig_hw
    input_h, input_w = mh * 4, mw * 4          # Input size before mask downsampling, typically by four.

    # Batch the shared prototype multiplication and keep scratch space bounded
    # when a frame contains many masks. In-place sigmoid avoids extra arrays.
    contours_list = []
    for offset in range(0, len(idx), 16):
        batch = mask_coef[idx[offset:offset + 16]] @ proto_flat
        np.negative(batch, out=batch)
        np.exp(batch, out=batch)
        batch += 1.0
        np.reciprocal(batch, out=batch)
        for values in batch:
            mask = values.reshape(mh, mw)

            # Upsample, remove letterbox padding and restore the original image size.
            mask_up = cv2.resize(mask, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
            crop_h = int(orig_h * scale)
            crop_w = int(orig_w * scale)
            mask_crop = mask_up[pad_h:pad_h + crop_h, pad_w:pad_w + crop_w]
            mask_orig = cv2.resize(mask_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

            binary = (mask_orig > 0.5).astype(np.uint8)
            found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if found:
                largest = max(found, key=cv2.contourArea)
                contours_list.append(largest.reshape(-1, 2).astype(np.float32))
            else:
                contours_list.append(np.zeros((0, 2), np.float32))

    boxes = BoxList(
        xywh=np.stack([cx[idx], cy[idx], w[idx], h[idx]], axis=1).astype(np.float32),
        cls=class_ids[idx].astype(np.int32),
        conf=confs[idx].astype(np.float32),
    )
    return boxes, MaskList(contours_list)


# Class names

def _read_names_json(model_path: str) -> dict[int, str]:
    """Read the model's .names.json sidecar mapping numeric strings to labels."""
    p = Path(model_path).with_suffix('.names.json')
    if p.exists():
        data = json.loads(p.read_text())
        return {int(k): str(v) for k, v in data.items()}
    return {}


# ONNX Runtime

class _OnnxBackend:
    def __init__(self, model_path: str, device: str = 'auto'):
        import onnxruntime as ort
        requested = str(device or 'auto').strip().lower()
        wants_cuda = requested in {'auto', 'cuda', 'gpu', '0'}

        # Newer onnxruntime-gpu releases can preload NVIDIA Python-wheel
        # libraries. Older simulator-compatible releases use the CUDA/cuDNN
        # libraries mounted by Studio into the virtual-robot container.
        if wants_cuda and hasattr(ort, 'preload_dlls'):
            try:
                ort.preload_dlls()
            except Exception as exc:
                print(
                    f'[OnnxBackend] CUDA runtime preload failed: {exc}',
                    flush=True,
                )

        available = set(ort.get_available_providers())
        if requested in {'cuda', 'gpu', '0'}:
            preferred = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        elif requested in {'openvino', 'intel'}:
            preferred = ['OpenVINOExecutionProvider', 'CPUExecutionProvider']
        elif requested in {'cpu'}:
            preferred = ['CPUExecutionProvider']
        else:
            # auto: prefer hardware acceleration, then the best CPU backend.
            preferred = [
                'CUDAExecutionProvider',
                'OpenVINOExecutionProvider',
                'CPUExecutionProvider',
            ]
        providers = [provider for provider in preferred if provider in available]
        if not providers:
            raise RuntimeError(
                f'No ONNX Runtime provider available for device={requested!r}; '
                f'available={sorted(available)}'
            )
        if requested in {'cuda', 'gpu', '0'} and 'CUDAExecutionProvider' not in available:
            print(
                '[OnnxBackend] CUDA requested but CUDAExecutionProvider is unavailable; '
                'falling back to CPUExecutionProvider',
                flush=True,
            )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # A six-robot match creates twelve ORT sessions. Bounding each session's
        # CPU pools avoids hundreds of worker threads if CUDA is unavailable.
        try:
            cpu_threads = max(1, int(os.environ.get('VISION_ORT_THREADS', '1')))
        except ValueError:
            cpu_threads = 1
        sess_opts.intra_op_num_threads = cpu_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._sess = ort.InferenceSession(model_path, sess_opts, providers=providers)
        used = self._sess.get_providers()[0]
        if requested in {'cuda', 'gpu', '0'} and used != 'CUDAExecutionProvider':
            print(
                '[OnnxBackend] CUDA requested but session creation fell back to '
                f'{used}; check CUDA/cuDNN libraries and Docker GPU passthrough',
                flush=True,
            )
        print(
            f'[OnnxBackend] requested device={requested}; using provider: {used} '
            f'(available={sorted(available)}, cpu_threads={cpu_threads})',
            flush=True,
        )
        self._input_name = self._sess.get_inputs()[0].name
        inp_shape = self._sess.get_inputs()[0].shape
        # Shape: [batch, channels, H, W]. Dynamic dimensions are strings.
        self.input_size = (
            int(inp_shape[2]) if isinstance(inp_shape[2], int) else 640,
            int(inp_shape[3]) if isinstance(inp_shape[3], int) else 640,
        )

    def read_names(self) -> dict[int, str]:
        """Read class metadata from the existing session without loading the model twice."""
        value = self._sess.get_modelmeta().custom_metadata_map.get('names')
        if value is not None:
            try:
                raw = ast.literal_eval(value)
                return {int(k): str(v) for k, v in raw.items()}
            except (ValueError, SyntaxError, TypeError, AttributeError):
                pass
        return {}

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        return self._sess.run(None, {self._input_name: blob})


# TensorRT

class _TrtBackend:
    def __init__(self, model_path: str):
        import pycuda.driver as cuda

        cuda.init()
        self._cuda = cuda
        # The ROS executor submits inference on worker threads. CUDA contexts
        # are thread-local, so activate the shared primary context on each call.
        self._cuda_context = cuda.Device(0).retain_primary_context()
        self._cuda_context.push()
        try:
            self._initialize(model_path)
        finally:
            self._cuda_context.pop()

    def _initialize(self, model_path: str):
        import tensorrt as trt

        cuda = self._cuda

        logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(logger)
        with open(model_path, 'rb') as f:
            engine = self._runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            raise RuntimeError(f'Failed to deserialize TensorRT engine: {model_path}')
        self._engine = engine

        context = engine.create_execution_context()
        stream  = cuda.Stream()

        inputs, outputs = [], []
        for i in range(engine.num_io_tensors):
            name  = engine.get_tensor_name(i)
            shape = tuple(engine.get_tensor_shape(name))
            dtype = trt.nptype(engine.get_tensor_dtype(name))
            host_buf   = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device_buf = cuda.mem_alloc(host_buf.nbytes)
            context.set_tensor_address(name, int(device_buf))
            entry = {'name': name, 'host': host_buf, 'device': device_buf, 'shape': shape}
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs.append(entry)
            else:
                outputs.append(entry)

        self._context  = context
        self._inputs   = inputs
        self._outputs  = outputs
        self._stream   = stream
        self._cuda     = cuda
        inp_shape = inputs[0]['shape']
        self.input_size = (int(inp_shape[2]), int(inp_shape[3]))

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        self._cuda_context.push()
        try:
            return self._run(blob)
        finally:
            self._cuda_context.pop()

    def _run(self, blob: np.ndarray) -> list[np.ndarray]:
        cuda = self._cuda
        inp = self._inputs[0]
        np.copyto(inp['host'], blob.ravel())
        cuda.memcpy_htod_async(inp['device'], inp['host'], self._stream)
        if not self._context.execute_async_v3(self._stream.handle):
            raise RuntimeError('TensorRT execute_async_v3 failed')
        for out in self._outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self._stream)
        self._stream.synchronize()
        return [out['host'].reshape(out['shape']).copy() for out in self._outputs]


# Public interface

class YOLORunner:
    """Expose a YOLO-compatible prediction interface for .onnx (ONNX Runtime) and .engine (TensorRT with
    PyCUDA). Prefer ONNX metadata, then the matching .names.json file, then numeric labels.
    """

    def __init__(self, model_path: str, task: str = 'detect', device: str = 'auto'):
        self._task = task
        ext = Path(model_path).suffix.lower()

        if ext == '.onnx':
            self._backend = _OnnxBackend(model_path, device=device)
            self._names   = self._backend.read_names() or _read_names_json(model_path)
        elif ext == '.engine':
            self._backend = _TrtBackend(model_path)
            self._names   = _read_names_json(model_path)
        else:
            raise ValueError(f'Unsupported model format: {ext}. Expected .onnx or .engine')

    @property
    def names(self) -> dict[int, str]:
        return self._names

    def predict(
        self,
        image: np.ndarray,
        conf: float = 0.5,
        **_kwargs,          # Ignore Ultralytics-specific arguments such as device and verbose.
    ) -> list[InferenceResult]:
        orig_hw = image.shape[:2]
        blob, scale, pad_w, pad_h = _letterbox(image, self._backend.input_size)
        outputs = self._backend.run(blob)
        # Raw YOLO outputs contain 4 box coordinates, class scores and (for
        # segmentation) mask coefficients. Engines need not carry class names.
        num_cls = min(outputs[0].shape[1:]) - 4
        if self._task == 'segment':
            num_cls -= outputs[1].shape[1]
        names = self._names or {i: str(i) for i in range(num_cls)}

        if self._task == 'segment':
            boxes, masks = _decode_segment(
                outputs[0], outputs[1], conf, num_cls,
                scale, pad_w, pad_h, orig_hw,
            )
        else:
            boxes = _decode_detect(
                outputs[0], conf, num_cls,
                scale, pad_w, pad_h,
            )
            masks = None

        return [InferenceResult(boxes=boxes, masks=masks, names=names)]
