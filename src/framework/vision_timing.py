"""Durations for the same latest exposure, ending at the decision snapshot."""


def vision_timings(ctx):
    frames = ctx.get("reference.frames")
    if not frames:
        return {}
    f = frames[-1]
    capture = round(f["stamp"] * 1e9)
    snapshot = round(ctx.now * 1e9)
    values = dict(ctx.get("reference.timing") or {})
    values["image_ms"] = (snapshot - capture) / 1e6
    values["tick_interval_ms"] = ctx.dt * 1000
    if len(frames) > 1:
        interval = f["stamp"] - frames[0]["stamp"]
        if interval > 0.:
            values["buffered_exposure_hz"] = (len(frames) - 1) / interval
    processed = ctx.get("reference.capture_stamp")
    if processed:
        values["processed_image_ms"] = (ctx.now - processed) * 1000
    if "_published_ns" in f:
        values["publish_age_ms"] = (f["_published_ns"] - capture) / 1e6
        values["vision_wait_ms"] = (snapshot - f["_published_ns"]) / 1e6
        values["vision_skipped"] = f["_skipped"]
    elif "_callback_ns" in f:
        if "_bridge_start_ns" in f and "_bridge_ready_ns" in f:
            values["bridge_input_age_ms"] = (f["_bridge_start_ns"] - capture) / 1e6
            values["bridge_build_ms"] = (f["_bridge_ready_ns"] - f["_bridge_start_ns"]) / 1e6
            values["json_delivery_ms"] = (f["_callback_ns"] - f["_bridge_ready_ns"]) / 1e6
        values["json_parse_ms"] = (f["_received_ns"] - f["_callback_ns"]) / 1e6
        values["after_callback_ms"] = (snapshot - f["_received_ns"]) / 1e6
    return values
