# Source and local adaptations

Copied from the local `k1_5v5_demo_1.7_qnn/src/bhuman_motion` checkout on 2026-11-26.
The B-Human license is retained in LICENSE.bhuman. The runner uses the matching
Booster C++ SDK and ONNX Runtime; neither the original brain nor vision is built.
Local changes: optional soccer-python remote shortcuts (LT+X strategy, LT+Y manual).
Global process/deployment locks deliberately retain the original names to prevent
this controller and the reference demo from concurrently controlling one robot.
Model SHA-256 values are retained; missing Git LFS objects are never fabricated.
The runner and DDS wire probe explicitly link Fast DDS 2.x and Fast CDR because
the Booster SDK static archive and public channel templates reference those
libraries. SDK-free core/simulation builds do not require these dependencies.

Explicit real-robot handoff also accepts standing Prepare (mode 1, body 2) and
stationary Soccer/InsideFoot (mode 4, body 10). The runner records the source
mode, rechecks the controller and actions, streams the measured stance and
requires Custom (mode 3, body 6) and preparation before reporting ready.
There is no automatic intermediate Prepare request. Server refusal (501)
is reported immediately; a transport timeout (100) still requires mode
feedback. Late confirmations are handled before releasing the deployment
lock. See the [K1 setup](../../README.md#first-k1-deployment).
