"""ctypes adapter for the actual B-Human C++ core, with CPU ONNX inference."""
from __future__ import annotations
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import numpy as np

F = C.POINTER(C.c_float)
D = C.POINTER(C.c_double)
Inference = C.CFUNCTYPE(C.c_int, C.c_int, F, C.c_int, F, C.c_int)
FILES = ('K1_walk.onnx', 'K1_kick_inner.onnx', 'K1_fast_standup.onnx', 'K1_getup.onnx')


class NativeCore:
    def __init__(self, library, config, models):
        import onnxruntime as ort
        self.config = str(config)
        models = Path(models)
        manifest = json.loads((models/'sha256.json').read_text())
        self.sessions = []
        self.input_shapes = []
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        for index, name in enumerate(FILES):
            path = models/name
            if index >= 2 and not path.is_file():
                self.sessions.append(None)
                self.input_shapes.append(None)
                continue
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
                raise ValueError(f'Missing/corrupt model or Git LFS pointer: {path}')
            session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
            inputs, outputs = session.get_inputs(), session.get_outputs()
            size, count = (344,13) if index==0 else (59,13) if index==1 else (72 if index==2 else 73,22)
            def batch_one(shape):
                shape = list(shape)
                if len(shape)==2 and (not isinstance(shape[0],int) or shape[0]<=0):
                    shape[0]=1
                return shape
            input_shape,output_shape=batch_one(inputs[0].shape),batch_one(outputs[0].shape)
            shapes = ([1,size], [size]) if index >= 2 else ([1,size],)
            if (len(inputs)!=1 or len(outputs)!=1 or inputs[0].type!='tensor(float)' or
                    outputs[0].type!='tensor(float)' or input_shape not in shapes or
                    output_shape not in ([1,count], [count])):
                raise ValueError(f'Unexpected model contract: {path}')
            # Fail before Custom takeover if a deployed policy cannot execute.
            prediction = session.run(None, {inputs[0].name: np.zeros(input_shape, dtype=np.float32)})[0]
            if prediction.size != count or not np.isfinite(prediction).all():
                raise ValueError(f'Invalid warmup output: {path}')
            self.sessions.append(session)
            self.input_shapes.append(input_shape)
        self.recovery_enabled = all(s is not None for s in self.sessions[2:])
        self._inference_error = ''
        self._callback = Inference(self._infer)
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.lib.bhm_ball_snapshot.argtypes = [C.c_void_p, D, C.c_int, C.c_int, C.c_int, C.c_int,
                                               C.c_uint, C.c_int64, C.c_int, C.c_double]
        self.lib.bhm_clear_arms.argtypes = [C.c_void_p]
        self.lib.bhm_arms.argtypes = [C.c_void_p, C.c_uint, C.c_uint]
        self.lib.bhm_arm_status.argtypes = [C.c_void_p]
        # Studio can update Python independently of the installed native bridge.
        self._ball_v2 = getattr(self.lib, 'bhm_ball_snapshot_v2', None)
        if self._ball_v2 is not None:
            self._ball_v2.argtypes = [*self.lib.bhm_ball_snapshot.argtypes, D]
        self._kick_status = getattr(self.lib, 'bhm_kick_status_v1', None)
        if self._kick_status is not None:
            self._kick_status.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int), F, F]
            self._kick_status.restype = C.c_char_p
        self.lib.bhm_ball_guard.argtypes = [C.c_void_p, C.c_uint, D, C.c_uint]
        self.lib.bhm_error.restype = C.c_char_p
        self.lib.bhm_create.argtypes = [C.c_char_p, Inference]
        self.lib.bhm_create.restype = C.c_void_p
        self.lib.bhm_destroy.argtypes = [C.c_void_p]
        self.lib.bhm_observe.argtypes = [C.c_void_p,C.c_double,F,F,F,F,C.c_int]
        self.lib.bhm_start.argtypes = [C.c_void_p,C.c_double]
        self.lib.bhm_resume.argtypes = [C.c_void_p,C.c_double]
        self.lib.bhm_walk_intercept.argtypes = [C.c_void_p, D]
        self.lib.bhm_step.argtypes = [C.c_void_p,C.c_double,C.c_double,F,C.c_int,C.c_float,C.c_float,F]
        self.lib.bhm_snapshot.argtypes = [C.c_void_p,F]
        self.lib.bhm_getup_start.argtypes = [C.c_void_p,C.c_double,C.c_int]
        self.lib.bhm_getup_step.argtypes = [C.c_void_p,C.c_double,C.c_int,F]
        self.handle = None
        self.reset()

    def _infer(self, kind, source, size, target, count):
        try:
            session = self.sessions[kind]
            if session is None:
                raise RuntimeError('Get-up models were not deployed')
            values = np.ctypeslib.as_array(source, shape=(size,))
            if kind == 1 and self._legacy_kick_velocity is not None:
                # Older bridges carry only approach velocity. Match buildKickInput
                # on a private copy of the 59-element kick observation.
                vx, vy = self._legacy_kick_velocity
                factor = .1 / max(1., math.hypot(vx, vy) / 2.)
                values = values.copy()
                values[51:53] = vx * factor, vy * factor
            shape = self.input_shapes[kind]
            prediction = session.run(None, {session.get_inputs()[0].name: values.reshape(shape)})[0].reshape(-1)
            if prediction.size != count or not np.isfinite(prediction).all():
                raise ValueError('Nonfinite/incorrect policy output')
            np.ctypeslib.as_array(target, shape=(count,))[:] = prediction
            return 0
        except Exception as error:
            self._inference_error = str(error)
            return -1

    def _check(self, result):
        if result < 0:
            raise RuntimeError(self._inference_error or self.lib.bhm_error().decode())
        return result

    @staticmethod
    def _array(values):
        return np.ascontiguousarray(values, dtype=np.float32)

    def reset(self):
        self.close()
        self._legacy_kick_velocity = None
        self.handle = self.lib.bhm_create(self.config.encode(), self._callback)
        if not self.handle:
            raise RuntimeError(self.lib.bhm_error().decode())

    def observe(self, now, q, dq, rpy, gyro, translate=True):
        arrays = [self._array(v) for v in (q,dq,rpy,gyro)]
        if [a.size for a in arrays] != [22,22,3,3]:
            raise ValueError('Expected 22 SERIAL joints and 3-axis IMU')
        self._check(self.lib.bhm_observe(self.handle, now, *(a.ctypes.data_as(F) for a in arrays), int(translate)))

    def start(self, now):
        self._check(self.lib.bhm_start(self.handle, now))

    def resume(self, now):
        self._check(self.lib.bhm_resume(self.handle, now))

    def ball(self, values=None, strong=False, just_hit=False, avoidance_side=0,
             token=0, stamp=0, controlled=False, intercept_seconds=0., *, kick_velocity=None):
        data = np.ascontiguousarray(values if values is not None else [0.]*13, dtype=np.float64)
        if data.size != 13:
            raise ValueError('Expected 13 ball/reference values')
        args = (self.handle, data.ctypes.data_as(D), int(values is not None), int(strong),
                int(just_hit), avoidance_side, token, stamp, int(controlled), intercept_seconds)
        if self._ball_v2 is not None:
            velocity = (C.c_double * 2)(*kick_velocity) if kick_velocity is not None else None
            self._check(self._ball_v2(*args, velocity))
        else:
            self._check(self.lib.bhm_ball_snapshot(*args))
            self._legacy_kick_velocity = (
                tuple(kick_velocity) if values is not None and kick_velocity is not None else None
            )

    def clear_arms(self):
        self._check(self.lib.bhm_clear_arms(self.handle))

    def arms(self, mask, keeper):
        self._check(self.lib.bhm_arms(self.handle, mask, keeper))

    def arm_status(self):
        return self.lib.bhm_arm_status(self.handle)

    def kick_status(self):
        if self._kick_status is None:
            return {}
        detour, braking = C.c_int(), C.c_int()
        distance, speed = C.c_float(), C.c_float()
        reason = self._kick_status(self.handle, C.byref(detour), C.byref(braking),
                                   C.byref(distance), C.byref(speed)).decode('ascii')
        return dict(kick_decision=reason, kick_detour=detour.value, avoidance_braking=bool(braking.value),
                    kick_ball_range_m=distance.value, kick_target_mps=speed.value if reason == 'active' else None)

    def ball_guard(self, mask, values):
        data = np.ascontiguousarray(values, dtype=np.float64)
        self._check(self.lib.bhm_ball_guard(self.handle, mask, data.ctypes.data_as(D), data.size))

    def walk_intercept(self, values=None):
        if values is None:
            self._check(self.lib.bhm_walk_intercept(self.handle, None))
            return
        data = np.ascontiguousarray(values, dtype=np.float64)
        if data.size != 12:
            raise ValueError('Expected 12 walk interception values')
        self._check(self.lib.bhm_walk_intercept(self.handle, data.ctypes.data_as(D)))

    def step(self, now, dt, velocity, visual, pitch, yaw):
        v, out = self._array(velocity), np.zeros(96,dtype=np.float32)
        self._check(self.lib.bhm_step(self.handle, now, dt, v.ctypes.data_as(F), int(visual), pitch, yaw, out.ctypes.data_as(F)))
        return out.tolist()

    def snapshot(self):
        out = np.zeros(4,dtype=np.float32)
        self._check(self.lib.bhm_snapshot(self.handle,out.ctypes.data_as(F)))
        return out.tolist()

    def getup_start(self, now, fast):
        self._check(self.lib.bhm_getup_start(self.handle,now,int(fast)))

    def getup_step(self, now, standing):
        out = np.zeros(88,dtype=np.float32)
        state = self._check(self.lib.bhm_getup_step(self.handle,now,int(standing),out.ctypes.data_as(F)))
        return state, out.tolist()

    def close(self):
        if self.handle:
            self.lib.bhm_destroy(self.handle)
            self.handle = None
