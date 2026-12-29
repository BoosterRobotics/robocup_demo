"""K1 port of B-Human WhistleDetector (2026), based on Nao Devils (2023).
See License.md and LicenseNaoDevils.txt alongside WhistleNetMk16.onnx.
"""
from collections import deque
from pathlib import Path

import cv2
import numpy as np


class WhistleDetector:
    rate = 16000
    size = 1024

    def __init__(self, net=None):
        self.net = (cv2.dnn.readNetFromONNX(str(Path(__file__).with_name("WhistleNetMk16.onnx")))
                    if net is None else net)
        self.window = (.54 - .46*np.cos(2*np.pi*np.arange(self.size)/self.size)).astype(np.float32)
        # The K1 captures 16 kHz, but the network expects the frequency
        # bins of a 22.05 kHz recording. Interpolate complex FFT components.
        self.bins = np.arange(self.size//2 + 1)
        self.target = self.bins * (22050 / self.rate)
        self.lo = int(2500*self.size/22050) + 1
        self.hi = int(3700*self.size/22050)
        self.reset()

    def reset(self):
        self.thresholds = deque(maxlen=25)
        self.maxima = deque(maxlen=200)
        self.arm()

    def arm(self):
        """Keep only noise calibration, never samples or a candidate from READY."""
        self.tail = np.empty(0, dtype=np.float32)
        self.windows = self.tested = self.candidates = 0
        self.weak = self.pm_reject = self.nn_reject = self.score_reject = 0
        self.strongest_hz = self.band_hz = 0
        self.band_peak = self.band_ratio = 0.
        self.peak = 0.
        self.last = self.best_at = self.reported = -100.
        self.best = self.count = 0
        self.window_bin = self.best_bin = 0

    def diagnostics(self):
        """One SET interval. Only counts and the strongest in-band window's peaks."""
        return (f"windows={self.windows} tested={self.tested} candidates={self.candidates} peak={self.peak:.3f} "
                f"weak={self.weak} pm_reject={self.pm_reject} "
                f"nn_tested={self.tested - self.weak - self.pm_reject} nn_reject={self.nn_reject} "
                f"score_reject={self.score_reject} strongest_hz={self.strongest_hz} "
                f"band_hz={self.band_hz} band_ratio={self.band_ratio:.3f}")

    def feed(self, mono, end, *, warmup=False):
        """Feed one contiguous block. Return (peak time, confidence ratio)."""
        data = np.concatenate((self.tail, mono))
        while len(data) >= self.size:
            stamp = end - (len(data) - self.size) / self.rate
            score = self._score(data[:self.size], warmup)
            data = data[self.size//2:]
            self.windows += 1
            if warmup:
                continue
            self.peak = max(self.peak, score)
            self.candidates += int(score > 1.)
            if stamp - self.last > .2:
                self.count = 0
            if score > 1. and stamp - self.reported >= 2.:
                self.last = stamp
                self.count += 1
                if self.count >= 2 and score > self.best:
                    self.best, self.best_at = score, stamp
                    self.best_bin = self.window_bin
        self.tail = data.copy()
        if self.best > 1. and end - self.best_at >= .2:
            score, self.best = self.best, 0.
            self.reported = self.best_at
            return self.best_at, score
        return None

    def _score(self, samples, warmup=False):
        fft = np.fft.rfft(samples * self.window)
        amps = np.abs(np.interp(self.target, self.bins, fft, right=.01+.01j))
        maximum = amps.max()
        self.maxima.append(maximum)
        noise = np.mean(amps > .25)
        self.thresholds.append(.4 + .6 * .4 * noise)
        if warmup or len(self.thresholds) < 25:
            return 0.
        self.tested += 1
        if maximum < .25 or not np.isfinite(maximum):
            self.weak += 1
            return 0.
        i = self.lo + np.argmax(amps[self.lo:self.hi])
        self.window_bin = int(i)
        peak = amps[i]
        if peak > self.band_peak:
            # FFT bins have already been remapped to 22.05 kHz. Keep both
            # frequencies from the same window so their ratio is meaningful.
            self.band_peak = peak
            self.strongest_hz = round(int(np.argmax(amps)) * 22050 / self.size)
            self.band_hz = round(int(i) * 22050 / self.size)
            self.band_ratio = peak / maximum
        slopes = abs(peak - amps[i-1]), abs(peak - amps[i+1])
        harmonic = amps[2*(self.lo-1):2*self.hi+1].max()
        strong = peak >= np.mean(self.maxima) and harmonic >= amps.mean()
        physical = (max(slopes) if strong else min(slopes)) * peak / maximum**2
        threshold = np.mean(self.thresholds)
        pm = physical * .6 / 1.4 * (1 - .4*noise)
        if pm <= .2 * threshold:
            self.pm_reject += 1
            return 0.
        db = 20 * np.log10(np.maximum(amps, 1.e-8))
        self.net.setInput(db.astype(np.float32).reshape(1, -1, 1))
        nn = float(self.net.forward().item()) * .8 / 1.4 * (1 - .4*noise)
        if not nn > .2 * threshold:
            self.nn_reject += 1
            return 0.
        score = float((pm + nn) / threshold)
        self.score_reject += int(score <= 1.)
        return score


class WhistleArray:
    """Keep the primary microphone and require two agreeing backups for a rescue."""

    threshold = 1.15

    def __init__(self, channels):
        # The worker runs all lanes sequentially. Share weights, never the
        # calibration, overlapping samples or candidate count.
        self.primary = WhistleDetector()
        self.backups = [WhistleDetector(self.primary.net) for _ in range(channels - 1)]
        self.arm()

    def arm(self, *, reset=False):
        for detector in (self.primary, *self.backups):
            if reset:
                detector.reset()
            else:
                detector.arm()
        self.pending = [None] * len(self.backups)
        self.reported = -100.
        self.source = "-"

    def diagnostics(self):
        lanes = (self.primary, *self.backups)
        peaks = ",".join(f"{d.peak:.3f}" for d in lanes)
        counts = ",".join(str(d.candidates) for d in lanes)
        return (f"{self.primary.diagnostics()} channel_peak={peaks} "
                f"channel_candidates={counts} confirmed_ch={self.source}")

    def feed(self, block, end, *, warmup=False):
        event = self.primary.feed(block[0], end, warmup=warmup)
        for i, detector in enumerate(self.backups):
            backup = detector.feed(block[i + 1], end, warmup=warmup)
            if backup and np.isfinite(backup[1]) and backup[1] > self.threshold:
                self.pending[i] = (*backup, detector.best_bin)
        if warmup:
            return None
        if event and event[1] > self.threshold:
            self.reported, self.source = event[0], "0"
            return event
        # Never pre-empt a primary event while its 200 ms peak hold runs.
        # The frequency is from the actual winning window, not the highest
        # amplitude anywhere in this SET epoch.
        if self.primary.best > self.threshold or len(self.pending) != 2 or not all(self.pending):
            return event
        (t1, s1, b1), (t2, s2, b2) = self.pending
        stamp = min(t1, t2)
        if (stamp - self.reported >= 2. and abs(t1 - t2) <= .10
                and abs(b1 - b2) <= 2 and 0. <= end - stamp <= .45):
            self.reported, self.source = stamp, "1+2"
            # Channels in one array are not independent teammates. Keep
            # this below the high-confidence single-sender radio threshold.
            return stamp, min(s1, s2, 1.90)
        return event
