"""
Resolved stage configs: config parts merged, plus dotted overrides, saved as the single file a stage reads.
"""
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from omegaconf import OmegaConf

_ABSENT = object()


def write_resolved_config(parts: Sequence[str | Path], overrides: Mapping[str, Any], dest: str | Path,
                          allow_new: Collection[str] = ()) -> Path:
    """
    Merge the config `parts`, set each dotted key of `overrides`, and save the result to `dest` (folders are created).

    No key may be set by two parts, so the order of the parts never decides a value. Every override key must exist
    in the merged parts, except the keys listed in `allow_new`, which are added. Raises ValueError (before anything
    is written) for a key set twice and for any other override key.
    """
    loaded = {str(part): OmegaConf.load(part) for part in parts}
    _check_disjoint(loaded)
    config = OmegaConf.merge(*loaded.values())
    unknown = [key for key in overrides
               if key not in allow_new and OmegaConf.select(config, key, default=_ABSENT) is _ABSENT]
    if unknown:
        raise ValueError(f"override keys not in the config merged from {list(loaded)}: {unknown}")
    OmegaConf.set_struct(config, False)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, dest)
    return dest


def _check_disjoint(loaded: Mapping[str, Any]) -> None:
    owners = {}
    for part, config in loaded.items():
        for key in _leaf_keys(OmegaConf.to_container(config)):
            owners.setdefault(key, []).append(part)
    # a key below a leaf of another part counts as set twice: the merge would let a scalar or empty section replace
    # the other part's section, or the reverse, depending on the order
    twice = {key: files + [part for below, parts in owners.items() if below.startswith(f"{key}.") for part in parts]
             for key, files in owners.items()}
    twice = {key: files for key, files in twice.items() if len(files) > 1}
    if twice:
        raise ValueError(f"keys set by more than one config part: {twice}")


def _leaf_keys(node: dict, prefix: str = "") -> list[str]:
    """Dotted keys of the values that are not sections; an empty section (or a bare `name:`) counts as a value."""
    keys = []
    for name, value in node.items():
        key = f"{prefix}{name}"
        keys += _leaf_keys(value, f"{key}.") if isinstance(value, dict) and value else [key]
    return keys
