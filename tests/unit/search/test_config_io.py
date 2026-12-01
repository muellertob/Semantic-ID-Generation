"""
Tests for search/config_io.py: a resolved stage config is its config parts merged, with exactly the given
overrides; a key set by two parts and an override that matches no key of the parts are rejected instead of being
decided by the order or added unused.
"""
import pytest
from omegaconf import OmegaConf

from search.config_io import write_resolved_config

# | key          | base       | override     | resolved     |
# |--------------|------------|--------------|--------------|
# | model.beta   | 6.0        | 0.25         | 0.25         |
# | model.levels | [8, 6, 6]  | [4, 4, 4, 4] | [4, 4, 4, 4] |
# | train.lr     | 0.01       | -            | 0.01         |
BASE_YAML = """\
model:
  beta: 6.0
  levels: [8, 6, 6]
train:
  lr: 0.01
"""


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(BASE_YAML)
    return path


def _load(path):
    return OmegaConf.to_container(OmegaConf.load(path))


def test_resolved_config_is_the_base_with_the_overrides(base, tmp_path):
    # dest lies in a folder that does not exist yet, as configs/ in a fresh trial folder
    dest = tmp_path / "trial" / "configs" / "quantizer.yaml"
    write_resolved_config([base], {"model.beta": 0.25, "model.levels": [4, 4, 4, 4]}, dest)
    assert _load(dest) == {"model": {"beta": 0.25, "levels": [4, 4, 4, 4]}, "train": {"lr": 0.01}}


def test_write_returns_the_destination_path(base, tmp_path):
    # the stages pass this path on to the stage function
    dest = tmp_path / "out.yaml"
    assert write_resolved_config([base], {"model.beta": 0.25}, dest) == dest


def test_base_file_is_left_unchanged(base, tmp_path):
    write_resolved_config([base], {"model.beta": 0.25}, tmp_path / "out.yaml")
    assert base.read_text() == BASE_YAML


def test_override_key_missing_from_the_base_is_rejected(base, tmp_path):
    # "betaa" is a typo of "beta": added silently, the searched value would never reach the model
    dest = tmp_path / "out.yaml"
    with pytest.raises(ValueError) as excinfo:
        write_resolved_config([base], {"model.betaa": 0.25}, dest)
    assert str(excinfo.value) == f"override keys not in the config merged from {[str(base)]}: ['model.betaa']"
    assert not dest.exists()


def test_allow_new_admits_the_named_new_key(base, tmp_path):
    # the driver's general.* keys are not in every base config
    dest = tmp_path / "out.yaml"
    write_resolved_config([base], {"general.meta_json": "m.json"}, dest, allow_new={"general.meta_json"})
    assert _load(dest) == {"model": {"beta": 6.0, "levels": [8, 6, 6]}, "train": {"lr": 0.01},
                           "general": {"meta_json": "m.json"}}


# Two parts of one stage config (data and quantizer, as in config/search/), and a third part that sets a key again:
# | key             | data part | quantizer part | other part | override | resolved (data + quantizer) |
# |-----------------|-----------|----------------|------------|----------|-----------------------------|
# | data.dataset    | amazon    | -              | -          | -        | amazon                      |
# | data.batch_size | -         | 1024           | 256        | -        | 1024                        |
# | model.beta      | -         | 0.25           | -          | 0.5      | 0.5                         |
DATA_YAML = """\
data:
  dataset: amazon
"""
QUANTIZER_YAML = """\
data:
  batch_size: 1024
model:
  beta: 0.25
"""


@pytest.fixture
def parts(tmp_path):
    data, quantizer = tmp_path / "data.yaml", tmp_path / "quantizer.yaml"
    data.write_text(DATA_YAML)
    quantizer.write_text(QUANTIZER_YAML)
    return [data, quantizer]


def test_parts_are_merged_with_the_overrides(parts, tmp_path):
    # data.* comes from both parts: the merge joins their sections instead of replacing one by the other
    dest = tmp_path / "out.yaml"
    write_resolved_config(parts, {"model.beta": 0.5}, dest)
    assert _load(dest) == {"data": {"dataset": "amazon", "batch_size": 1024}, "model": {"beta": 0.5}}


def test_parts_are_left_unchanged(parts, tmp_path):
    write_resolved_config(parts, {"model.beta": 0.5}, tmp_path / "out.yaml")
    assert [part.read_text() for part in parts] == [DATA_YAML, QUANTIZER_YAML]


def test_key_set_by_two_parts_is_rejected(parts, tmp_path):
    # with both parts setting data.batch_size, the order of the parts would decide the value silently
    other = tmp_path / "other.yaml"
    other.write_text("data:\n  batch_size: 256\n")
    dest = tmp_path / "out.yaml"
    with pytest.raises(ValueError) as excinfo:
        write_resolved_config([*parts, other], {}, dest)
    assert str(excinfo.value) == ("keys set by more than one config part: "
                                  f"{{'data.batch_size': [{str(parts[1])!r}, {str(other)!r}]}}")
    assert not dest.exists()


def test_override_key_missing_from_the_merged_parts_is_rejected(parts, tmp_path):
    # "betaa" is in neither part; the message names every part, since the key could belong in any of them
    dest = tmp_path / "out.yaml"
    with pytest.raises(ValueError) as excinfo:
        write_resolved_config(parts, {"model.betaa": 0.5}, dest)
    assert str(excinfo.value) == (f"override keys not in the config merged from {[str(part) for part in parts]}: "
                                  "['model.betaa']")
    assert not dest.exists()


def test_section_and_value_of_the_same_key_in_two_parts_are_rejected(parts, tmp_path):
    # a bare "model:" loads as null: merged after the quantizer part, it would drop model.beta without an error
    bare = tmp_path / "bare.yaml"
    bare.write_text("model:\n")
    dest = tmp_path / "out.yaml"
    with pytest.raises(ValueError) as excinfo:
        write_resolved_config([*parts, bare], {}, dest)
    assert str(excinfo.value) == ("keys set by more than one config part: "
                                  f"{{'model': [{str(bare)!r}, {str(parts[1])!r}]}}")
    assert not dest.exists()
