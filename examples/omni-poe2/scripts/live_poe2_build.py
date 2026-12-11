#!/usr/bin/env python3
"""Path of Exile 2 current-meta SSF Build Advisor, Passive Tree Guide & Clipboard Item Scorer.

Parses PoE2's built-in `Ctrl+C` clipboard item tooltip text (zero game memory reading) and scores
weapons, shields, and armor against curated current-meta PoE2 SSF builds from `poe2_builds.json`.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_BUILDS_JSON = Path(__file__).resolve().with_name("poe2_builds.json")

_CANONICAL_WEAPON_CLASSES: dict[str, str] = {
    "bow": "bow", "bows": "bow",
    "crossbow": "crossbow", "crossbows": "crossbow",
    "wand": "wand", "wands": "wand",
    "sceptre": "sceptre", "sceptres": "sceptre",
    "staff": "staff", "staves": "staff",
    "quarterstaff": "quarterstaff", "quarterstaves": "quarterstaff",
    "dagger": "dagger", "daggers": "dagger",
    "one hand mace": "one hand mace", "one hand maces": "one hand mace",
    "two hand mace": "two hand mace", "two hand maces": "two hand mace",
    "one hand sword": "one hand sword", "one hand swords": "one hand sword",
    "two hand sword": "two hand sword", "two hand swords": "two hand sword",
    "one hand axe": "one hand axe", "one hand axes": "one hand axe",
    "two hand axe": "two hand axe", "two hand axes": "two hand axe",
    "spear": "spear", "spears": "spear",
    "quiver": "quiver", "quivers": "quiver",
    "shield": "shield", "shields": "shield",
    "focus": "focus", "foci": "focus",
}


def _canonical_item_class(item_class: str) -> str:
    norm = re.sub(r"\s+", " ", (item_class or "").strip().lower())
    return _CANONICAL_WEAPON_CLASSES.get(norm, norm)

_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)")
_NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class ParsedPoe2Item:
    """Structured stats extracted from PoE2's `Ctrl+C` item tooltip text."""

    item_class: str = "Unknown"
    rarity: str = "Normal"
    name: str = "Unknown Item"
    base_type: str = ""
    pdps: float = 0.0
    edps: float = 0.0
    cdps: float = 0.0
    total_dps: float = 0.0
    aps: float = 0.0
    crit_chance_pct: float = 0.0
    armour: float = 0.0
    evasion: float = 0.0
    energy_shield: float = 0.0
    block_chance_pct: float = 0.0
    stats: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ItemEvaluation:
    """Build-specific rating for a parsed PoE2 item."""

    build_id: str
    build_name: str
    item: ParsedPoe2Item
    score: float
    tier: str
    verdict: str
    weapon_match: bool
    highlights: list[str]
    missing: list[str]
    summary: str


def load_builds(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load `poe2_builds.json` keyed by build `id`."""
    p = path if path is not None else _BUILDS_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    builds = data.get("builds") or []
    return {str(b["id"]): b for b in builds if isinstance(b, dict) and b.get("id")}


def list_build_summaries(path: Path | None = None) -> list[tuple[str, str, str]]:
    """Return `(id, name, tier)` tuples for all configured builds."""
    return [(bid, str(b.get("name", bid)), str(b.get("tier", ""))) for bid, b in load_builds(path).items()]


def get_build(build_id: str | None, path: Path | None = None) -> dict[str, Any]:
    """Return the requested build dict (defaulting to `ed_contagion_lich` if omitted)."""
    builds = load_builds(path)
    if not builds:
        raise ValueError("poe2_builds.json contains no builds")
    if not build_id:
        return builds.get("ed_contagion_lich") or next(iter(builds.values()))
    key = build_id.strip().lower()
    if key in builds:
        return builds[key]
    for bid, b in builds.items():
        if key in bid.lower() or key in str(b.get("name", "")).lower():
            return b
    avail = ", ".join(sorted(builds))
    raise ValueError(f"unknown PoE2 build `{build_id}` (available: {avail})")


def get_passive_recommendation(build: dict[str, Any], level: int = 45) -> str:
    """Return the passive skill tree checkpoint matching `level`."""
    lvl = max(1, min(100, int(level)))
    checkpoints = build.get("passive_tree_checkpoints") or []
    for cp in checkpoints:
        if lvl <= int(cp.get("max_level", 100)):
            return str(cp.get("focus", ""))
    return str(checkpoints[-1].get("focus", "")) if checkpoints else ""


def _avg_ranges(line: str) -> float:
    total = 0.0
    for lo, hi in _RANGE_RE.findall(line):
        total += 0.5 * (float(lo) + float(hi))
    return total


def _first_float(line: str, default: float = 0.0) -> float:
    m = _NUM_RE.search(line)
    return float(m.group(1)) if m else default


def _add_stat(stats: dict[str, float], key: str, val: float) -> None:
    if math.isfinite(val) and val != 0.0:
        stats[key] = stats.get(key, 0.0) + val


def parse_poe2_item_text(raw: str) -> ParsedPoe2Item:
    """Parse standard Path of Exile 2 `Ctrl+C` clipboard item text into structured stats."""
    text = (raw or "").replace("\r\n", "\n").strip()
    if not text:
        return ParsedPoe2Item()

    sections = [
        [ln.strip() for ln in sec.splitlines() if ln.strip()]
        for sec in re.split(r"\n-{4,}\n", text)
        if sec.strip()
    ]
    item_class = "Unknown"
    rarity = "Normal"
    name = "Unknown Item"
    base_type = ""
    if sections:
        header_lines: list[str] = []
        for ln in sections[0]:
            low = ln.lower()
            if low.startswith("item class:"):
                item_class = ln.split(":", 1)[1].strip()
            elif low.startswith("rarity:"):
                rarity = ln.split(":", 1)[1].strip()
            else:
                header_lines.append(ln)
        if header_lines:
            name = header_lines[0]
            base_type = header_lines[-1] if len(header_lines) > 1 else header_lines[0]

    phys_avg = ele_avg = chaos_avg = aps = crit_pct = 0.0
    armour = evasion = energy_shield = block_pct = 0.0
    stats: dict[str, float] = {}

    for sec in sections[1:]:
        for ln in sec:
            low = ln.lower()
            if low.startswith("physical damage:"):
                phys_avg = _avg_ranges(ln)
            elif low.startswith("elemental damage:"):
                ele_avg = _avg_ranges(ln)
            elif low.startswith("chaos damage:"):
                chaos_avg = _avg_ranges(ln)
            elif low.startswith("attacks per second:"):
                aps = _first_float(ln)
            elif low.startswith("critical hit chance:") or low.startswith("critical strike chance:"):
                crit_pct = _first_float(ln)
            elif low.startswith("armour:"):
                armour = _first_float(ln)
            elif low.startswith("evasion rating:") or low.startswith("evasion:"):
                evasion = _first_float(ln)
            elif low.startswith("energy shield:"):
                energy_shield = _first_float(ln)
            elif low.startswith("block chance:") or low.startswith("chance to block:"):
                block_pct = _first_float(ln)
            elif low.startswith("spirit:"):
                _add_stat(stats, "spirit", _first_float(ln))
            else:
                _parse_mod_line(low, stats)

    pdps = phys_avg * aps if aps > 0.0 else 0.0
    edps = ele_avg * aps if aps > 0.0 else 0.0
    cdps = chaos_avg * aps if aps > 0.0 else 0.0
    total_dps = pdps + edps + cdps

    cls_low = item_class.lower()
    if "shield" in cls_low:
        stats["shield_armour"] = max(stats.get("shield_armour", 0.0), armour)
    stats["armour"] = max(stats.get("armour", 0.0), armour)
    stats["evasion"] = max(stats.get("evasion", 0.0), evasion)
    stats["energy_shield"] = max(stats.get("energy_shield", 0.0), energy_shield)
    stats["block_chance_pct"] = max(stats.get("block_chance_pct", 0.0), block_pct)
    stats["pdps"] = pdps
    stats["edps"] = edps
    stats["total_dps"] = total_dps
    if crit_pct > 0.0:
        stats["crit_chance_pct"] = max(stats.get("crit_chance_pct", 0.0), crit_pct)

    return ParsedPoe2Item(
        item_class=item_class,
        rarity=rarity,
        name=name,
        base_type=base_type,
        pdps=pdps,
        edps=edps,
        cdps=cdps,
        total_dps=total_dps,
        aps=aps,
        crit_chance_pct=crit_pct,
        armour=armour,
        evasion=evasion,
        energy_shield=energy_shield,
        block_chance_pct=block_pct,
        stats=stats,
    )


def _parse_mod_line(low: str, stats: dict[str, float]) -> None:
    """Extract numeric build-relevant modifiers from one lowercased PoE2 mod line."""
    m = re.search(r"\+(\d+)\s+to level of all(?:\s+([a-z ]+?))?\s+skills?", low)
    if m:
        lvl = float(m.group(1))
        kind = (m.group(2) or "").strip()
        if not kind:
            for k in ("plus_chaos_skills", "plus_spell_skills", "plus_minion_skills", "plus_projectile_skills", "plus_melee_skills"):
                _add_stat(stats, k, lvl)
        elif "chaos" in kind:
            _add_stat(stats, "plus_chaos_skills", lvl)
        elif "minion" in kind:
            _add_stat(stats, "plus_minion_skills", lvl)
        elif "projectile" in kind:
            _add_stat(stats, "plus_projectile_skills", lvl)
        elif "melee" in kind:
            _add_stat(stats, "plus_melee_skills", lvl)
        elif "spell" in kind or "cold" in kind or "fire" in kind or "lightning" in kind or "physical" in kind:
            _add_stat(stats, "plus_spell_skills", lvl)
        return

    if "chaos damage over time multiplier" in low or "damage over time multiplier" in low:
        _add_stat(stats, "chaos_dot_multi", _first_float(low))
    elif "increased spell damage" in low:
        _add_stat(stats, "spell_damage_pct", _first_float(low))
    elif "increased chaos damage" in low:
        _add_stat(stats, "chaos_damage_pct", _first_float(low))
    elif "increased elemental damage with attacks" in low:
        _add_stat(stats, "elem_attack_pct", _first_float(low))
    elif "increased attack speed" in low:
        _add_stat(stats, "attack_speed_pct", _first_float(low))
    elif "increased cast speed" in low:
        _add_stat(stats, "cast_speed_pct", _first_float(low))
    elif "critical damage bonus" in low or "critical strike multiplier" in low:
        _add_stat(stats, "crit_multi_pct", _first_float(low))
    elif "increased critical" in low and "chance" in low:
        _add_stat(stats, "crit_chance_pct", _first_float(low) * 0.15)
    elif "minions deal" in low and "increased damage" in low:
        _add_stat(stats, "minion_damage_pct", _first_float(low))
    elif "minions have" in low and "maximum life" in low:
        _add_stat(stats, "minion_life_pct", _first_float(low))
    elif "to maximum life" in low:
        _add_stat(stats, "max_life", _first_float(low))
    elif "to maximum energy shield" in low:
        _add_stat(stats, "energy_shield", _first_float(low))
    elif "to spirit" in low:
        _add_stat(stats, "spirit", _first_float(low))
    elif "increased mana regeneration" in low:
        _add_stat(stats, "mana_regen_pct", _first_float(low))
    elif "increased movement speed" in low:
        _add_stat(stats, "move_speed_pct", _first_float(low))
    elif "minions have" in low and ("resistance" in low or "resistances" in low):
        return
    elif "to all elemental resistances" in low:
        v = _first_float(low)
        _add_stat(stats, "fire_res", v)
        _add_stat(stats, "total_ele_res", v * 3.0)
    elif "to fire and cold resistances" in low or "to fire and lightning resistances" in low:
        v = _first_float(low)
        _add_stat(stats, "fire_res", v)
        _add_stat(stats, "total_ele_res", v * 2.0)
    elif "to cold and lightning resistances" in low:
        _add_stat(stats, "total_ele_res", _first_float(low) * 2.0)
    elif "to fire resistance" in low:
        v = _first_float(low)
        _add_stat(stats, "fire_res", v)
        _add_stat(stats, "total_ele_res", v)
    elif "to cold resistance" in low or "to lightning resistance" in low:
        _add_stat(stats, "total_ele_res", _first_float(low))
    elif "to chaos resistance" in low:
        _add_stat(stats, "chaos_res", _first_float(low))


def _is_weapon_or_offhand(item_class: str) -> bool:
    norm = re.sub(r"\s+", " ", (item_class or "").strip().lower())
    return norm in _CANONICAL_WEAPON_CLASSES


def _format_stat_highlight(key: str, val: float) -> str:
    labels = {
        "plus_chaos_skills": f"+{val:.0f} Chaos Skills",
        "plus_spell_skills": f"+{val:.0f} Spell Skills",
        "plus_projectile_skills": f"+{val:.0f} Proj Skills",
        "plus_melee_skills": f"+{val:.0f} Melee Skills",
        "plus_minion_skills": f"+{val:.0f} Minion Skills",
        "chaos_dot_multi": f"+{val:.0f}% DoT Multi",
        "spell_damage_pct": f"{val:.0f}% Spell Dmg",
        "chaos_damage_pct": f"{val:.0f}% Chaos Dmg",
        "pdps": f"{val:.0f} pDPS",
        "edps": f"{val:.0f} eDPS",
        "attack_speed_pct": f"{val:.0f}% Atk Spd",
        "cast_speed_pct": f"{val:.0f}% Cast Spd",
        "crit_chance_pct": f"{val:.1f}% Crit",
        "crit_multi_pct": f"+{val:.0f}% Crit Bonus",
        "shield_armour": f"{val:.0f} Shield Arm",
        "block_chance_pct": f"{val:.0f}% Block",
        "spirit": f"+{val:.0f} Spirit",
        "minion_damage_pct": f"{val:.0f}% Minion Dmg",
        "max_life": f"+{val:.0f} Life",
        "energy_shield": f"{val:.0f} ES",
        "total_ele_res": f"{val:.0f}% Ele Res",
        "fire_res": f"{val:.0f}% Fire Res",
        "chaos_res": f"{val:.0f}% Chaos Res",
        "move_speed_pct": f"{val:.0f}% Move Spd",
    }
    return labels.get(key, f"{key}:{val:.0f}")


def score_item_for_build(raw_or_item: str | ParsedPoe2Item, build: dict[str, Any]) -> ItemEvaluation:
    """Score a PoE2 item against `build`'s weapon or armor stat-weight profile (`0..100`)."""
    item = parse_poe2_item_text(raw_or_item) if isinstance(raw_or_item, str) else raw_or_item
    is_wep = _is_weapon_or_offhand(item.item_class)
    pref_weps = {_canonical_item_class(str(w)) for w in (build.get("preferred_weapons") or [])}
    canon_cls = _canonical_item_class(item.item_class)
    weapon_match = (not is_wep) or (canon_cls in pref_weps)

    weights = dict(build.get("weapon_stat_weights" if is_wep else "armor_stat_weights") or {})
    contribs: list[tuple[float, str, float]] = []
    missing: list[str] = []
    raw_points = 0.0
    for k, w in weights.items():
        val = float(item.stats.get(k, 0.0))
        wf = float(w)
        if not (math.isfinite(val) and math.isfinite(wf)):
            continue
        pts = val * wf
        if pts > 0.0:
            raw_points += pts
            contribs.append((pts, k, val))
        elif wf >= 0.8:
            missing.append(k)

    # Normalize into intuitive 0..100 scale (`~130` raw points == 100 S-tier endgame roll),
    # then cap mismatched weapon classes (e.g. a Bow on a Crossbow build) to <= 25/100.
    norm_score = max(0.0, min(100.0, (raw_points / 130.0) * 100.0))
    if is_wep and not weapon_match:
        norm_score *= 0.25
    if norm_score >= 78.0 and weapon_match:
        tier, verdict = "S", "UPGRADE"
    elif norm_score >= 58.0 and weapon_match:
        tier, verdict = "A", "STRONG KEEP"
    elif norm_score >= 38.0 and weapon_match:
        tier, verdict = "B", "USABLE / CRAFT"
    elif norm_score >= 20.0:
        tier, verdict = "C", "EARLY / SIDEGRADE"
    else:
        tier, verdict = "D", "VENDOR"

    contribs.sort(key=lambda t: t[0], reverse=True)
    highlights = [_format_stat_highlight(k, v) for _, k, v in contribs[:4]]
    top_str = " · ".join(highlights[:3]) if highlights else ("wrong weapon base" if not weapon_match else "no priority mods")
    summary = f"{tier}-TIER ({norm_score:.0f}/100) {verdict} · {item.name} · {top_str}"

    return ItemEvaluation(
        build_id=str(build.get("id", "custom")),
        build_name=str(build.get("name", "Build")),
        item=item,
        score=norm_score,
        tier=tier,
        verdict=verdict,
        weapon_match=weapon_match,
        highlights=highlights,
        missing=missing[:3],
        summary=summary,
    )


def read_clipboard_text(tk_root: Any = None) -> str | None:
    """Read plain UTF-8/Unicode text from the OS clipboard safely (returns `None` if unavailable)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            cf_unicodetext = 13
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            u32.OpenClipboard.argtypes = [wintypes.HWND]
            u32.OpenClipboard.restype = wintypes.BOOL
            u32.GetClipboardData.argtypes = [wintypes.UINT]
            u32.GetClipboardData.restype = wintypes.HANDLE
            u32.CloseClipboard.argtypes = []
            u32.CloseClipboard.restype = wintypes.BOOL
            k32.GlobalSize.argtypes = [wintypes.HGLOBAL]
            k32.GlobalSize.restype = ctypes.c_size_t
            k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
            k32.GlobalLock.restype = wintypes.LPVOID
            k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
            k32.GlobalUnlock.restype = wintypes.BOOL

            if not u32.OpenClipboard(None):
                return None
            try:
                handle = u32.GetClipboardData(cf_unicodetext)
                if not handle:
                    return None
                nbytes = int(k32.GlobalSize(handle))
                max_chars = nbytes // 2
                if max_chars <= 0:
                    return None
                ptr = k32.GlobalLock(handle)
                if not ptr:
                    return None
                try:
                    return ctypes.wstring_at(ptr, max_chars).split("\x00", 1)[0]
                finally:
                    k32.GlobalUnlock(handle)
            finally:
                u32.CloseClipboard()
        except Exception:
            return None
    if tk_root is not None:
        try:
            return str(tk_root.clipboard_get())
        except Exception:
            return None
    try:
        import tkinter as tk

        r = tk.Tk()
        r.withdraw()
        try:
            return str(r.clipboard_get())
        finally:
            r.destroy()
    except Exception:
        return None
