"""The settings of ``Folo.train`` that ``folo train`` takes as ``--set KEY=VALUE``: LoRA and the experiment trackers."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

from ._cli import _setting
from ._ffi import _require_bool
from .errors import _invalid_config

_SWITCHES = ("lora_train_bn", "lora_save_adapter", "csv", "tensorboard", "jsonl")
# The only texts of settings that a callback may send. A test compares them with `folo describe train`.
_CHOICES = {
    "recipe": ("standard", "frontier", "vit", "convnext"), "optimizer": ("auto", "sgd", "adamw", "musgd"), "head": ("o2m", "o2o", "end2end"),
    "lr_schedule": ("linear", "cosine", "wsd", "one_cycle", "one-cycle", "cosine_restarts", "cosine-restarts"), "cache": ("none", "ram", "disk"),
    "batch": ("auto",),
    "lora_target": ("backbone_and_neck", "all_conv1x1", "all_linear", "attention_qkv_proj"),
}
_NAME = re.compile(r"[a-z0-9_.]+")
_DEVICE = re.compile(r"auto|cpu|gpu(:(all|\d{1,3}(,\d{1,3})*))?")


def read_overrides(overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``overrides`` with the keys as the program reads them, which ignores spaces around them. Refuses a key that is set twice."""
    read: Dict[str, Any] = {}
    taken: List[str] = []
    for key, value in (overrides or {}).items():
        name = str(key).strip()
        if "=" in name:  # The program would take the rest for a part of the value.
            raise _invalid_config(f"a key of overrides cannot contain `=`: `{name}`")
        leaves = _leaves(name, value)
        if name in read or (twice := _overlap(leaves, taken)):
            raise _invalid_config(f"`{name if name in read else twice[0]}` is set twice in overrides")
        read[name] = value
        taken += leaves
    return read


def training_keys(lora: Mapping[str, Any], trackers: Mapping[str, Any], overrides: Mapping[str, Any], *, resumed: bool) -> Dict[str, Any]:
    """The training keys that these arguments stand for, together with ``overrides`` from :func:`read_overrides`."""
    lora = {name: value for name, value in lora.items() if value is not None}
    trackers = {name: value for name, value in trackers.items() if value is not None}
    given = {**lora, **trackers}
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
    if clash := _overlap(keys, [leaf for name, value in overrides.items() for leaf in _leaves(name, value)]):
        raise _invalid_config(f"`{'`, `'.join(clash)}` is set twice: in overrides, and by an argument of train()")
    return {**keys, **overrides}


def _leaves(name: str, value: Any) -> List[str]:
    """The keys that ``--set NAME=VALUE`` sets. An object sets the keys in it, also when it is given as JSON text."""
    try:
        value = json.loads(_setting(value))
    except ValueError:
        pass  # Plain text.
    return _object_leaves(name, value)


def _object_leaves(name: str, value: Any) -> List[str]:
    if isinstance(value, dict):
        return [leaf for part, item in value.items() for leaf in _object_leaves(f"{name}.{part}", item)]
    return [name]


def _overlap(keys: Iterable[str], others: Iterable[str]) -> List[str]:
    """Those of ``keys`` that ``others`` set too, in whole or in part."""
    others = [f"{other}." for other in others]
    return sorted(key for key in keys if any(f"{key}.".startswith(other) or other.startswith(f"{key}.") for other in others))


def public_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """What a callback may send to a service: numbers, switches, and the known choices.

    Any other text stays here. It can be a path, the name of a dataset, an address or a password. The patterns of a
    ``lora_target`` are such a text too: they become ``custom``.
    """
    shown = {
        name: value for name, value in settings.items()
        if _NAME.fullmatch(name) and (isinstance(value, (bool, int, float)) or _is_choice(name, value))
    }
    if settings.get("lora_target") is not None:
        shown.setdefault("lora_target", "custom")
    return shown


def _is_choice(name: str, value: Any) -> bool:
    return isinstance(value, str) and (value in _CHOICES.get(name, ()) or name == "device" and _DEVICE.fullmatch(value) is not None)
