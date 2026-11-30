"""Tests for search/layout.py."""
from pathlib import Path

import pytest

from search.layout import job_path, trial_folder, trial_number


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
