"""Booster Studio team entry. Only the soccer tournament runner supplies this roster."""
import os
from pathlib import Path
import signal
import subprocess
import threading

from booster_agent_framework import AgentBase, AgentFeatures


class DemoTeamAgent(AgentBase):
    def __init__(self):
        super().__init__(AgentFeatures(enable_orchestration=False))
        self.process = None

    def on_agent_activated(self):
        if self.process and self.process.poll() is None:
            return
        root = Path(os.environ["IMAGE_LOAD_PATH"]) / "res" / "brain"
        install = root / "install"
        programs = ("lib/brain/brain_node", "lib/bhuman_motion/bs_motion")
        resources = ("lib/libbehaviortree_cpp.so", "lib/libboost_python310.so.1.74.0",
                     "lib/libonnxruntime.so.1", "share/bhuman_motion/config/k1.yaml",
                     "share/bhuman_motion/models/K1_walk.onnx", "share/bhuman_motion/models/K1_kick_inner.onnx",
                     "share/bhuman_motion/models/K1_fast_standup.onnx", "share/bhuman_motion/models/K1_getup.onnx")
        for name in (*programs, *resources):
            path = install / name
            if not path.is_file() or not path.stat().st_size or (name in programs and not os.access(path, os.X_OK)):
                raise RuntimeError(f"Missing or unusable {path}. Run ./studio/build.sh --home-only and redeploy.")
        env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        # Keep Studio's SDK/ROS environment intact in the framework process.
        # On VR 0.9.10, /usr/local has NumPy 2, but cv_bridge needs the SDK's NumPy 1.
        for key, path in (("AMENT_PREFIX_PATH", install), ("LD_LIBRARY_PATH", install / "lib"),
                          ("PYTHONPATH", "/opt/booster/python3/site-packages"),
                          ("PYTHONPATH", install / "local/lib/python3.10/dist-packages")):
            env[key] = os.pathsep.join(filter(None, [str(path), env.get(key)]))
        self.process = subprocess.Popen(
            ["/usr/bin/python3", "-u", str(Path(__file__).with_name("team.py")), str(root)],
            env=env, start_new_session=True)
        threading.Thread(target=self._watch, args=(self.process,), daemon=True).start()

    def _watch(self, process):
        code = process.wait()
        if self.process is process:
            self.logger.error(f"K1 5v5 team exited unexpectedly ({code}). Check the Agent log.")
            # The runner must see a failure, not a healthy Agent with no team.
            os.kill(os.getpid(), signal.SIGTERM)

    def on_agent_deactivated(self):
        self.on_agent_close()

    def on_agent_close(self):
        process, self.process = self.process, None
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
