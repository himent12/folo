"""The settings of ``Folo.train`` that ``folo train`` takes as ``--set KEY=VALUE``: LoRA and the experiment trackers."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from ._ffi import _require_bool
from .errors import _invalid_config

_SWITCHES = ("lora_train_bn", "lora_save_adapter", "csv", "tensorboard", "jsonl")
# Settings whose text is a choice. The text of any other can be a path, an address or a password.
_CHOICES = frozenset(("recipe", "optimizer", "lr_schedule", "head", "batch", "device", "cache", "amp", "lora_target"))


def training_keys(
    lora: Mapping[str, Any], trackers: Mapping[str, Any], overrides: Optional[Mapping[str, Any]], *, resumed: bool,
) -> Dict[str, Any]:
    """The training keys that these arguments stand for, together with ``overrides``."""
    lora = {name: value for name, value in lora.items() if value is not None}
    trackers = {name: value for name, value in trackers.items() if value is not None}
    given, overrides = {**lora, **trackers}, dict(overrides or {})
    if resumed and given:
        raise _invalid_config(f"a resumed run keeps its settings: leave `{'`, `'.join(given)}` out")
    for name in _SWITCHES:
        if name in given:
            _require_bool(given[name], name=name)
    if lora and not (lora.get("lora_rank") or overrides.get("lora_rank")) and set(lora) != {"lora_rank"}:
        raise _invalid_config(f"`{'`, `'.join(name for name in lora if name != 'lora_rank')}` only applies with a lora_rank above 0")
    if isinstance(target := lora.get("lora_target"), (list, tuple)):
        lora["lora_target"] = {"custom_patterns": list(target)}
    keys = {**lora, **{f"trackers.{name}": value for name, value in trackers.items()}}
    nested = overrides.get("trackers")  # {"trackers": {"csv": True}} sets the same key as {"trackers.csv": True}.
    also = {f"trackers.{name}" for name in nested} if isinstance(nested, Mapping) else set()
    if clash := sorted(set(keys) & (set(overrides) | also)):
        raise _invalid_config(f"`{'`, `'.join(clash)}` is set twice: in overrides, and by an argument of train()")
    return {**keys, **overrides}


def public_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """What a callback may send to a service: numbers, switches, and the text of known choices.

    An unknown text stays here. It can be a path, the name of a dataset, an address or a password.
    """
    return {
        name: value for name, value in settings.items()
        if isinstance(value, (bool, int, float)) or name in _CHOICES and value is not None
    }
