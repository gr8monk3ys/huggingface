"""Every Hub repo a project names must be one the publisher actually makes.

Folders and Hub repos have different names, so an id typed from memory looks
right and points nowhere. That already happened: both paper Spaces read
``cs-ml-academic-papers`` while the dataset is published as
``academic-papers-dataset``, and load_papers() falls back quietly, so they
answered from about 20 built-in papers instead of the corpus.
"""

import re

import pytest

import papers
from conftest import ROOT, load_local_module

publish = load_local_module("publish_to_hub_ids", "scripts/publish_to_hub.py")

PUBLISHED = {u.repo_id for u in publish.plan().uploads}
# github.com/gr8monk3ys/... is a different host with different names.
HUB_ID = re.compile(rf"(?<!github\.com/){publish.NAMESPACE}/[\w-]+")


@pytest.mark.parametrize("folder", sorted(publish.published_folders()))
def test_every_hub_id_in_a_project_is_published(folder):
    for path in publish.project_files(ROOT / folder):
        unknown = set(HUB_ID.findall(path.read_text())) - PUBLISHED
        assert not unknown, (
            f"{path.relative_to(ROOT)} names {sorted(unknown)}, which "
            f"scripts/publish_to_hub.py never publishes; use an id from its tables"
        )


def test_the_paper_spaces_read_the_dataset_that_is_published():
    dataset = publish.plan(only="datasets").uploads[0]
    assert papers.DATASET_ID == dataset.repo_id
