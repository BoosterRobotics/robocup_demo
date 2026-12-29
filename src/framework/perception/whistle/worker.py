"""Isolated ALSA and OpenCV process. Only event metadata leaves this process."""
import array
import ctypes as C
import fcntl
import termios
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import time

from .detector import WhistleArray, cv2, np


def capture_plan(device, encoded, cards=Path("/proc/asound"), alsa=None):
    """Return ALSA sources and a fallback format for inconclusive probes."""
    if not encoded or device != "default":
        return (device,), encoded
    for card in sorted(cards.glob("card[0-9]*")):
        try:
            usb = (card / "stream0").read_text()
            name = (card / "id").read_text().strip()
        except OSError:
            continue  # hot unplug or not a USB card
        capture = usb.partition("Capture:")[2]
        if ("nationalchip" not in usb.lower() or not re.search(r"Channels:\s+6\b", capture)
                or "S16_LE" not in capture or "16000" not in capture
                or not re.fullmatch(r"[A-Za-z0-9_-]+", name)):
            continue
        # Even arrays with the same USB ID can deliver different formats.
        # This preference only breaks ties; compare actual samples on open.
        try:
            decode = (card / "usbid").read_text().strip().lower() != "1d6b:a4a7"
        except OSError:
            decode = True
        # Do not route array data through PulseAudio's remix/resampler.
        # The Booster dsnoop mapping may still point at a previous card.
        raw = f"hw:CARD={name},DEV=0"
        try:
            config = (alsa or Path.home() / ".asoundrc").read_text()
        except OSError:
            return (raw,), decode
        number = card.name[4:]
        if (f'pcm "hw:{number},0"' in config and "pcm.boosteraec_capture" in config
                and "pcm.nc_capture_dsnoop" in config):
            return ("boosteraec_capture", raw), decode
        return (raw,), decode
    return (device,), encoded


def capture_block(data, channels, decoder):
    if decoder is not None:
        return decoder.decode(data)
    samples = np.frombuffer(data, "<i2").reshape(-1, channels)
    return samples[:, :3].T.astype(np.float32) / 32768.


class DuerWen:
    """K1 six-channel S16 layout from AudioProvider::duerWenDecode."""
    def __init__(self):
        self.api = C.CDLL(str(Path(__file__).with_name("libduerwen_wakeup_DOA_v1.1.0_20251113.so")))
        self.handle = C.c_void_p()
        self.api.Duerwen_wakeup_init.argtypes = [C.POINTER(C.c_void_p), C.c_int]
        self.api.Duerwen_wakeup_three_write_data.argtypes = [C.c_void_p] + [C.POINTER(C.c_short)] * 8
        self.api.Duerwen_wakeup_unit.argtypes = [C.c_void_p]
        self.buffers = np.zeros((8, 1024), dtype=np.int16)
        self.ptrs = [v.ctypes.data_as(C.POINTER(C.c_short)) for v in self.buffers]
        if self.api.Duerwen_wakeup_init(C.byref(self.handle), 0) or not self.handle:
            raise RuntimeError("DuerWen init failed")

    def decode(self, raw):
        self.buffers[:4] = np.frombuffer(raw, dtype="<i2").reshape(1024, 6)[:, :4].T
        if self.api.Duerwen_wakeup_three_write_data(self.handle, *self.ptrs):
            raise RuntimeError("DuerWen decode failed")
        # Same three buffers exposed by B-Human's K1 AudioProvider.
        return self.buffers[:3].astype(np.float32) / 32768.

    def close(self):
        self.api.Duerwen_wakeup_unit(self.handle)


class ArrayFormat:
    """Select a single interpretation of the K1 array during noise calibration."""

    window = np.hanning(1024).astype(np.float32)

    def __init__(self, decoder, prefer_decode):
        self.decoder = decoder
        self.prefer_decode = prefer_decode
        self.decoded = None
        self.pending = []

    def decode(self, data):
        if self.decoded is not None:
            return capture_block(data, 6, self.decoder if self.decoded else None)
        pcm = capture_block(data, 6, None)
        if not pcm.any():
            self.pending.clear()
            return pcm
        decoded = self.decoder.decode(data)
        self.pending.append((pcm, decoded))
        if len(self.pending) < 6:
            return None
        # Wrong decoding (or none on encoded data) introduces broadband
        # noise. A whistle or motor tone already present on reopen can
        # dominate RMS and adjacent differences, but not the median FFT bin.
        samples = np.stack(self.pending)
        spectrum = np.abs(np.fft.rfft(samples * self.window))
        floors = np.median(spectrum, axis=-1) / np.linalg.norm(self.window)
        raw_floor, dec_floor = floors[:, 0], floors[:, 1]

        def cleaner(a, b):
            better = (a > 0) & (b >= .01) & (a * 2 < b)
            return np.count_nonzero(better.sum(axis=1) >= 2) >= 4

        use_decoded = cleaner(dec_floor, raw_floor)
        use_pcm = cleaner(raw_floor, dec_floor)
        self.decoded = bool(use_decoded or (self.prefer_decode and not use_pcm))
        print(f"[whistle] array format={'duerwen' if self.decoded else 'pcm'} "
              f"pcm_floor={np.median(raw_floor):.5f} decoded_floor={np.median(dec_floor):.5f} "
              f"conclusive={use_decoded or use_pcm}",
              file=sys.stderr, flush=True)
        # Six blocks fit inside the detector's 25-window warm-up. Feed
        # them exactly once, in order, without extending the startup delay.
        block = np.concatenate(samples[:, int(self.decoded)], axis=1)
        self.pending.clear()
        return block

    def close(self):
        self.decoder.close()


def open_decoder(device, encoded, devices, prefer_decode):
    if encoded and device == "default" and devices != ("default",):
        try:
            return ArrayFormat(DuerWen(), prefer_decode)
        except (OSError, RuntimeError) as exc:
            print(f"[whistle] cannot probe DuerWen, using PCM: {exc}", file=sys.stderr, flush=True)
            return None
    return DuerWen() if prefer_decode else None


class MicLevels:
    """Accumulate per-channel SET statistics, not audio or overlapping FFT windows."""

    def __init__(self, channels):
        self.samples = 0
        self.energy = np.zeros(channels)
        self.peak = np.zeros(channels)
        self.clipped = np.zeros(channels, dtype=np.int64)

    def add(self, block):
        self.samples += block.shape[1]
        self.energy += np.sum(block * block, axis=1, dtype=np.float64)
        self.peak = np.maximum(self.peak, np.abs(block).max(axis=1))
        self.clipped += np.count_nonzero((block <= -1.) | (block >= 32767/32768), axis=1)

    def diagnostics(self):
        def values(array):
            return ",".join(f"{x:.6f}" for x in array)

        count = max(1, self.samples)
        return (f"mic_ch=0 mic_samples={self.samples} mic_rms={values(np.sqrt(self.energy/count))} "
                f"mic_peak={values(self.peak)} mic_clip_pct={values(100 * self.clipped/count)}")


def listen(control, device, encoded):
    cv2.setNumThreads(1)
    detector = WhistleArray(3 if encoded else 1)
    decoder = None
    channels = 6 if encoded else 1
    size = channels * 1024 * 2
    proc = None
    epoch = 0
    until = retry = 0.
    data = bytearray()
    discard = 0
    failed_device = None
    previous_formats = {}

    def summary(reason):
        if epoch > 0:
            print(f"[whistle] epoch={epoch} end={reason} {detector.diagnostics()} {levels.diagnostics()}",
                  file=sys.stderr, flush=True)
    try:
        while True:
            now = time.monotonic()
            if proc and (now > until or not epoch):
                summary("expired")
                stop(proc)
                proc = None
            if epoch and now <= until and not proc and now >= retry:
                devices, decode = capture_plan(device, encoded)
                selected = next((d for d in devices if d != failed_device), devices[0])
                # Keep a format preference, never audio or an old detection.
                # Probe afresh even on the same device (e.g. a USB reconnect).
                if decoder:
                    decoder.close()
                decoder = open_decoder(device, encoded, devices, previous_formats.get(devices, decode))
                fmt = "auto" if isinstance(decoder, ArrayFormat) else "duerwen" if decoder else "pcm"
                print(f"[whistle] opening capture={selected} format={fmt}", file=sys.stderr, flush=True)
                detector.arm(reset=True)
                levels = MicLevels(min(3, channels))
                first = True
                silent = 0
                discard = 0
                data.clear()
                proc = subprocess.Popen(["arecord", "-q", "-D", selected, "-t", "raw", "-f", "S16_LE",
                                         "-r", "16000", "-c", str(channels), "--period-size=1024",
                                         "--buffer-size=4096"], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, bufsize=0)
                last_read = now
            ready, _, _ = select.select([control, proc.stdout] if proc else [control], [], [], .2)
            if control in ready:
                request = control.recv(128)
                if not request:
                    break
                session, expiry = request.split()
                if epoch != int(session) and proc:
                    if epoch < 0 < int(session) and now <= until:
                        # The pipe may contain part of a 6-channel block.
                        # Discard queued data and one complete period, keeping
                        # channel alignment. A pre-SET window can never vote.
                        queued = array.array("i", [0])
                        fcntl.ioctl(proc.stdout, termios.FIONREAD, queued, True)
                        discard = (len(data) + queued[0] + size - 1) // size + 1
                        if isinstance(decoder, ArrayFormat):
                            decoder.pending.clear()
                        print(f"[whistle] arm epoch={int(session)} background={len(detector.primary.thresholds)} "
                              f"discard_blocks={discard}", file=sys.stderr, flush=True)
                        detector.arm()
                    else:
                        summary("disarmed")
                        stop(proc)
                        proc = None
                epoch, until = int(session), float(expiry)
                continue

            if not proc:
                continue
            now = time.monotonic()
            if now > until:
                continue
            if proc.stdout in ready:
                chunk = os.read(proc.stdout.fileno(), size - len(data))
                if chunk and now - last_read < .45:
                    data.extend(chunk)
                    last_read = now
                    if len(data) == size:
                        if discard:
                            discard -= 1
                            data.clear()
                            continue
                        block = capture_block(data, channels, decoder)
                        data.clear()
                        if block is None:
                            continue
                        # A working ALSA pipe can deliver nothing but zeros.
                        # Reopen on digital silence only, not low room noise.
                        silent = silent + 1 if not np.any(block) else 0
                        if silent >= 12:
                            summary("digital_silence")
                            print(f"[whistle] all channels zero on {selected}; check capture device",
                                  file=sys.stderr, flush=True)
                            stop(proc)
                            proc = None
                            failed_device, retry = selected, now + .5
                            continue
                        if first:
                            if isinstance(decoder, ArrayFormat) and decoder.decoded is not None:
                                previous_formats[devices] = decoder.decoded
                            print(f"[whistle] receiving {channels}ch audio at 16000 Hz", file=sys.stderr, flush=True)
                            first = False
                        if epoch > 0:
                            levels.add(block)
                        event = detector.feed(block, now, warmup=epoch < 0)
                        if event:
                            control.send(f"{epoch} {event[0]} {event[1]}".encode())
                    continue
            elif now - last_read < .45:
                continue
            summary("no_data")
            stop(proc)
            proc = None
            failed_device, retry = selected, now + .5
            print("[whistle] no microphone data, retrying while armed", file=sys.stderr, flush=True)
    finally:
        if proc:
            stop(proc)
        if decoder:
            decoder.close()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=.3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    proc.stdout.close()


if __name__ == "__main__":
    with socket.socket(fileno=0) as control:
        try:
            listen(control, sys.argv[1], sys.argv[2] == "duerwen")
        except (KeyboardInterrupt, BrokenPipeError, ConnectionResetError):
            pass
