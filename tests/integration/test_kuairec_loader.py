"""
Integration tests for the KuaiRec functions of data/loader.py on a tiny synthetic dataset in a
temporary working directory. Every view is at 14:00 Beijing time on the given day of August 2020
with watch ratio 1.5; the subset is SMALL (k = 2). The encoder is replaced by a Mock that maps
each item text to a fixed vector and fails on any other text.

    user  views (video, day)              video  text             vector
    1     9 d1, 10 d2, 9 d3, 10 d4, 11 d9  9      类别：宠物；简介：九    [1, 2]
    2     10 d1, 9 d2, 10 d3, 9 d4, 11 d10 10     类别：宠物；简介：十    [3, 4]
                                           11     类别：宠物；简介：十一  [5, 6]

The caption file also holds video 12, which has no view. Item ids 9 = 0, 10 = 1, 11 = 2; the
2-core keeps everything. GTS with q 0.75 / 0.75: t_test = d4, t_val = d3. Warm items: 9, 10;
cold: 11. Train rows: user 1 history [0, 1] -> target 0, user 2 history [1, 0] -> target 1.
"""
import hashlib
import os
import shutil
from unittest.mock import patch

import pytest
import torch

from data.loader import (KUAIREC_FORMAT_VERSION, KUAIREC_SUBSET, kuairec_data_path, load_kuairec,
                         load_kuairec_sequences, load_kuairec_split)
from data.protocols import SplitConfig

SMALL = {**KUAIREC_SUBSET, "k": 2}
GTS = SplitConfig("gts", 0.75, 0.75)
RAW = "dataset/kuairec/raw"
PROCESSED = "dataset/kuairec/processed"

D1 = 1596261600  # unix seconds of 2020-08-01 14:00:00 Beijing time
D = {day: D1 + (day - 1) * 86400 for day in (1, 2, 3, 4, 9, 10)}
VIEWS = [(1, 9, 1), (1, 10, 2), (1, 9, 3), (1, 10, 4), (1, 11, 9),
         (2, 10, 1), (2, 9, 2), (2, 10, 3), (2, 9, 4), (2, 11, 10)]
CAPTIONS = {9: "九", 10: "十", 11: "十一", 12: "十二"}
TEXTS = ["类别：宠物；简介：九", "类别：宠物；简介：十", "类别：宠物；简介：十一"]
VECTORS = dict(zip(TEXTS, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
EXPECTED_SEQUENCES = [(1, [0, 1, 0, 1, 2], [D[1], D[2], D[3], D[4], D[9]]),
                      (2, [1, 0, 1, 0, 2], [D[1], D[2], D[3], D[4], D[10]])]
MD5 = hashlib.md5(repr(EXPECTED_SEQUENCES).encode()).hexdigest()
DATA_FILE = "data_kuairec_2020-08-01_2020-08-10_wr1.0_k2_qwen3-embedding-0.6b.pt"


def write_raw():
    matrix = ["user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio"] + [
        f"{user},{video},15000,10000,2020-08-{day:02d} 14:00:00.000,202008{day:02d},{D[day]}.000,1.5"
        for user, video, day in VIEWS]
    captions = ["video_id,manual_cover_text,caption,topic_tag,first_level_category_id,first_level_category_name,"
                "second_level_category_id,second_level_category_name,third_level_category_id,third_level_category_name"
                ] + [f"{video},UNKNOWN,{caption},[],1,宠物,-124,UNKNOWN,-124,UNKNOWN" for video, caption in CAPTIONS.items()]
    for name, lines in (("big_matrix.csv", matrix), ("kuairec_caption_category.csv", captions)):
        with open(f"{RAW}/{name}", "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(RAW)
    write_raw()
    fake = lambda texts, model_name, revision: torch.tensor([VECTORS[t] for t in texts])
    with patch("data.loader.encode_with_sentence_transformer", side_effect=fake) as mock:
        yield mock


def test_subset_constant_holds_the_decided_subset():
    # the one place of window, threshold, core, encoder and revision
    assert KUAIREC_SUBSET == {"start": "2020-08-01 00:00:00", "end": "2020-08-10 23:59:59", "min_watch_ratio": 1.0,
                              "k": 5, "encoder": "Qwen/Qwen3-Embedding-0.6B",
                              "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"}


def test_data_file_name_encodes_window_threshold_k_and_encoder():
    # another subset must never read this file
    assert kuairec_data_path(KUAIREC_SUBSET) == (
        "dataset/kuairec/processed/data_kuairec_2020-08-01_2020-08-10_wr1.0_k5_qwen3-embedding-0.6b.pt")


def test_first_call_builds_the_data_file(encoder):
    # everything a later run needs is in this one file
    load_kuairec_split(GTS, subset=SMALL)
    data = torch.load(kuairec_data_path(SMALL), weights_only=False)
    x = data.pop("x")  # a dict holding a tensor cannot be compared with ==
    assert data == {"video_ids": [9, 10, 11], "sequences": EXPECTED_SEQUENCES, "texts": TEXTS,
                    "sequences_md5": MD5, "meta": {"format_version": KUAIREC_FORMAT_VERSION, **SMALL}}
    assert torch.equal(x, torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.float32))


def test_encoder_gets_the_dataset_texts_in_item_order_once(encoder):
    # row i of x must be item i; video 12 has no view and is not encoded
    load_kuairec_split(GTS, subset=SMALL)
    assert encoder.call_args_list == [((TEXTS, SMALL["encoder"], SMALL["revision"]),)]


def test_later_calls_read_neither_the_raw_files_nor_the_encoder(encoder):
    # the training server has neither the raw files nor the model
    first = load_kuairec_split(GTS, subset=SMALL)
    shutil.rmtree(RAW)
    second = load_kuairec_split(GTS, subset=SMALL)
    assert (second["stats"], second["history"]["train"]["itemId"], encoder.call_count) == (
        first["stats"], first["history"]["train"]["itemId"], 1)


def test_data_file_with_another_format_version_raises(encoder):
    # a file built under older rules must not be used
    load_kuairec_split(GTS, subset=SMALL)
    data = torch.load(kuairec_data_path(SMALL), weights_only=False)
    data["meta"]["format_version"] = 0
    torch.save(data, kuairec_data_path(SMALL))
    with pytest.raises(ValueError, match="does not match"):
        load_kuairec_split(GTS, subset=SMALL)


def test_another_encoder_revision_raises_instead_of_reusing_old_embeddings(encoder):
    # the file name has no revision, so only the meta tells the two models apart
    load_kuairec_split(GTS, subset=SMALL)
    with pytest.raises(ValueError, match="does not match"):
        load_kuairec_split(GTS, subset={**SMALL, "revision": "0123abc"})


def test_leave_one_out_protocol_raises_before_any_data_is_built(encoder):
    # only the global temporal split is defined; the check must not wait for the encoding
    with pytest.raises(ValueError, match="only the global temporal split"):
        load_kuairec_split(SplitConfig("loo"), subset=SMALL)
    assert (os.path.exists(PROCESSED), encoder.call_count) == (False, 0)


def test_split_file_name_carries_the_sequence_md5(encoder):
    # ties the cached split to the sequences it was built from
    load_kuairec_split(GTS, subset=SMALL)
    assert sorted(os.listdir(PROCESSED)) == [
        DATA_FILE, f"split_kuairec_2020-08-01_2020-08-10_wr1.0_k2_{MD5[:8]}_gts_q0.75-0.75.pt"]


def test_train_returns_the_embeddings_of_the_warm_items(encoder):
    # Stage 1 is fitted on the warm items only; 11 is first viewed after t_val
    x = load_kuairec(GTS, "none", "train", subset=SMALL)
    assert torch.equal(x, torch.tensor([[1, 2], [3, 4]], dtype=torch.float32))


def test_test_returns_the_embeddings_of_the_cold_items(encoder):
    # the complement of the warm items
    x = load_kuairec(GTS, "none", "test", subset=SMALL)
    assert torch.equal(x, torch.tensor([[5, 6]], dtype=torch.float32))


def test_all_returns_every_item_in_item_id_order(encoder):
    # SID generation needs a code for every item, row i for item i
    x = load_kuairec(GTS, "none", "all", subset=SMALL)
    assert torch.equal(x, torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.float32))


def test_normalization_uses_the_statistics_of_the_warm_items(encoder):
    # warm mean [2, 3]; the mean of all three items would be [3, 4]
    x = load_kuairec(GTS, "center", "all", subset=SMALL)
    assert torch.equal(x, torch.tensor([[-1, -1], [1, 1], [3, 3]], dtype=torch.float32))


def test_sequences_return_the_gts_train_rows_with_user_and_item_counts(encoder):
    # the Stage-2 scripts read exactly this tuple
    sequences, num_users, num_items = load_kuairec_sequences(GTS, subset=SMALL)
    train = sequences["train"]
    assert (num_users, num_items, train["userId"].tolist(), train["itemId"],
            train["itemId_fut"].tolist()) == (2, 3, [1, 2], [[0, 1], [1, 0]], [0, 1])
