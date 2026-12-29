"""ROS-independent registry for state, topic bindings and observers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .core import Context, ContextObserver


@dataclass(frozen=True)
class TopicQoS:
    """Use KEEP_LAST everywhere. Each input binding specifies the remaining QoS settings."""

    depth: int = 1
    reliable: bool = True
    transient_local: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError("topic QoS depth must be a positive integer")


@dataclass(frozen=True)
class TopicSpec:
    key: str
    topic: str
    msg_type: type
    parse: Callable[[Any], Any] | None = None
    qos: TopicQoS = field(default_factory=TopicQoS)


@dataclass(frozen=True)
class Provider:
    """Semantic outputs are unique. A later validation stage produces a new view."""

    observer: ContextObserver
    priority: int
    provides: str
    requires: tuple[str, ...] = ()


def schedule(providers, inputs=()):
    """Resolve a pipeline before registering any observer or subscribing to ROS."""
    available = set(inputs)
    outputs = set()
    for provider in providers:
        if provider.provides in available or provider.provides in outputs:
            raise ValueError(f"Duplicate provider: {provider.provides}")
        outputs.add(provider.provides)
    ordered = sorted(providers, key=lambda p: p.priority)
    for provider in ordered:
        missing = set(provider.requires) - available
        if missing:
            raise ValueError(f"{provider.provides}: missing or misordered inputs {sorted(missing)}")
        available.add(provider.provides)
    return tuple(ordered)


class ContextRegistry:
    """Declare derived state and input mappings separately. Each topic and key has one subscription. Fuse
    multiple sources through an observer. Startup options are read-only.
    """

    def __init__(
        self,
        context: Context,
        *,
        options: Mapping[str, object] | None = None,
        logger=None,
    ) -> None:
        self._context = context
        self.options = MappingProxyType(dict(options or {}))
        self.logger = logger
        self._topics: list[TopicSpec] = []
        self.pipeline: tuple[Provider, ...] = ()

    def install(self, providers, *, inputs=()):
        if self.pipeline:
            raise ValueError("A context pipeline is already installed")
        self.pipeline = schedule(providers, inputs)
        for provider in self.pipeline:
            self.observer(provider.observer, priority=provider.priority)

    @property
    def context(self) -> Context:
        """Use Context itself during registration instead of exposing a separate store."""
        return self._context

    @property
    def topics(self) -> tuple[TopicSpec, ...]:
        return tuple(self._topics)

    def state(self, key: str, default: object = None) -> None:
        """Declare a non-topic input without replacing existing state."""
        if not key or not all(part.isidentifier() for part in key.split(".")):
            raise ValueError(f"invalid context key: {key!r}")
        self.context.register(key, default)

    def topic(
        self,
        *,
        key: str,
        topic: str,
        msg_type: type,
        parse: Callable[[Any], Any] | None = None,
        default: object = None,
        qos: TopicQoS | None = None,
    ) -> None:
        """Bind a message to a Context key. Ignore messages for which parse returns None."""
        if not topic or any(char.isspace() for char in topic):
            raise ValueError(f"invalid topic name: {topic!r}")
        for spec in self._topics:
            if spec.key == key or spec.topic == topic:
                raise ValueError(
                    f"duplicate context topic registration: {key!r} / {topic!r}; "
                    f"already registered as {spec.key!r} / {spec.topic!r}"
                )
        self.state(key, default)
        self._topics.append(TopicSpec(key, topic, msg_type, parse, qos or TopicQoS()))

    def observer(self, observer: ContextObserver, *, priority: int = 100) -> None:
        """Run on each frame. The observer declares outputs in register_context(context)."""
        self.context.register_observer(observer, priority=priority)
