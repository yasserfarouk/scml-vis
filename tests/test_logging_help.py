"""Tests for detecting missing logs and shortening agent type names."""

import pandas as pd

from scml_vis.compiler import VISDATA_FOLDER, shorten_type_name, table_path
from scml_vis.logging_help import (
    SECTION_TABLES,
    diagnose,
    guide_markdown,
    missing_visdata_tables,
)


def _table(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"a": [1]}).to_parquet(path)


def test_missing_folder():
    d = diagnose("/nonexistent/scml/logs")
    assert not d.exists and not d.usable
    assert "does not exist" in d.summary()


def test_empty_folder(tmp_path):
    d = diagnose(tmp_path)
    assert not d.usable and not d.stats_not_logged
    assert "no SCML world or tournament logs" in d.summary()


def test_world_without_stats(tmp_path):
    _table(tmp_path / "agents.parquet")
    d = diagnose(tmp_path)
    assert not d.usable and d.stats_not_logged
    assert "log_stats_every=1" in d.summary()


def test_world_with_stats_in_any_format(tmp_path):
    for name in ("stats.parquet", "stats.csv.parquet"):
        folder = tmp_path / name
        _table(folder / "agents.parquet")
        _table(folder / name)
        _table(folder / "contracts.parquet")
        _table(folder / "negotiations.parquet")
        d = diagnose(folder)
        assert d.usable and not d.missing_optional, name
        assert table_path(folder, "stats.csv") == folder / name


def test_world_missing_negotiations(tmp_path):
    _table(tmp_path / "agents.parquet")
    _table(tmp_path / "stats.parquet")
    _table(tmp_path / "contracts.parquet")
    assert diagnose(tmp_path).missing_optional == ["negotiations"]


def test_tournament_with_unlogged_worlds_is_reported(tmp_path):
    _table(tmp_path / "w1" / "agents.parquet")
    _table(tmp_path / "w2" / "agents.parquet")
    d = diagnose(tmp_path)
    assert len(d.worlds_without_stats) == 2
    assert "2 worlds" in d.summary()


def test_visdata_folder_is_resolved_to_its_parent(tmp_path):
    (tmp_path / VISDATA_FOLDER).mkdir()
    assert diagnose(tmp_path / VISDATA_FOLDER).folder == tmp_path


def test_missing_visdata_tables(tmp_path):
    assert missing_visdata_tables(tmp_path) == list(SECTION_TABLES)
    for name in SECTION_TABLES:
        (tmp_path / f"{name}.csv").write_text("a\n1\n")
    (tmp_path / "offers.csv").write_text("")
    assert missing_visdata_tables(tmp_path) == ["offers"]


def test_guide_mentions_every_logging_setting():
    guide = guide_markdown()
    for setting in (
        "log_stats_every",
        "saved_details_level",
        "compact",
        "log_file_level",
        "log_negotiations",
        "storage_format",
        "scml run2024",
        "scml tournament2024",
    ):
        assert setting in guide


def test_shorten_type_name():
    adapter = "scml.oneshot.sysagents.DefaultOneShotAdapter"
    full = "scml_agents.scml2024.oneshot.coyoteteam.group2.Group2"
    assert shorten_type_name(f"{adapter}:{full}") == (
        "scml_agents.scml2024.oneshot.coyoteteam.Group2"
    )
    assert (
        shorten_type_name(f"{adapter}:scml.oneshot.agents.rand.RandDistOneShotAgent")
        == "scml.RandDistOneShotAgent"
    )
    assert shorten_type_name("Group2") == "Group2"
    assert shorten_type_name(None) is None
