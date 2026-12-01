"""Tests for search/layout.py."""
from pathlib import Path

import pytest

from search.layout import job_path, rerun_folder, study_dir, study_name, study_parts, trial_folder, trial_number


def test_a_study_is_named_after_its_folder_relative_to_the_search_root():
    # one name for Optuna, the folder and the export
    assert study_name("toys", "A", "rqvae") == "toys/A-rqvae"


def test_a_study_folder_is_named_phase_dash_quantizer_inside_its_dataset():
    assert study_dir("/search", "toys", "A", "rqvae") == Path("/search/toys/A-rqvae")


def test_a_study_folder_is_read_as_dataset_phase_and_quantizer():
    assert study_parts("/search/toys/B-rqkmeans") == ("toys", "B", "rqkmeans")


# a study folder is <phase>-<quantizer>, each part without "-"
@pytest.mark.parametrize("name", ["queue", "A-rq-vae", "-rqvae"])
def test_a_folder_that_is_no_study_folder_is_refused(name):
    with pytest.raises(ValueError, match="is no study folder"):
        study_parts(Path("/search/toys") / name)


def test_a_trial_folder_is_named_after_the_four_digit_trial_number():
    assert trial_folder("/search/toys/A-rqvae", 7) == Path("/search/toys/A-rqvae/trial_0007")


@pytest.mark.parametrize("name, number", [("trial_0007", 7), ("trial_12345", 12345)])
def test_the_trial_number_is_read_back_from_the_folder_name(name, number):
    # beyond 9999 the name grows a digit, and the number must still come back
    assert trial_number(Path("/search/toys/A-rqvae") / name) == number


# a trial folder is "trial_" with at least four digits and nothing after them
@pytest.mark.parametrize("name", ["seed_7", "trial_7", "trial_0007_old"])
def test_a_folder_that_is_no_trial_folder_has_no_trial_number(name):
    with pytest.raises(ValueError, match="is no trial folder"):
        trial_number(Path("/search/toys/rerun") / name)


def test_a_job_is_named_after_its_study_trial_and_seed():
    assert job_path("/search/toys", "final", "B-rqvae", 12, 1) == Path("/search/toys/queue/final/B-rqvae-t0012-s1.json")


@pytest.mark.parametrize("attempt, folder", [(0, "seed_1"), (2, "seed_1-retry2")])
def test_a_rerun_folder_holds_the_kind_and_from_the_first_retry_on_the_attempt(attempt, folder):
    # the kind keeps a confirm and a final run of one seed apart; a retry never reuses a failed attempt's folder
    job = "/search/toys/queue/final/B-rqvae-t0012-s1.json"

    assert rerun_folder(job, attempt) == Path("/search/toys/rerun/final/B-rqvae-t0012") / folder


def test_a_file_that_is_no_rerun_job_has_no_rerun_folder():
    with pytest.raises(ValueError, match="is no rerun job"):
        rerun_folder("/search/toys/queue/final/B-rqvae-t0012-s1.claim-0", 0)
