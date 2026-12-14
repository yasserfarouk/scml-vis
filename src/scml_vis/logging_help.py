"""Explains to users why a folder has no visualization data and how to log some.

Shared by the Streamlit presenter and the command line interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from scml_vis.compiler import (
    ASSIGNED_CONFIGS_FILE,
    CONTRACTS_FILE,
    NEGOTIATIONS_FILE,
    SCORES_FILE,
    STATS_FILE,
    VISDATA_FOLDER,
    has_table,
)

__all__ = [
    "LogDiagnosis",
    "diagnose",
    "SECTION_TABLES",
    "PYTHON_EXAMPLE",
    "CLI_EXAMPLE",
    "LOG_LEVELS_MD",
    "guide_markdown",
    "missing_visdata_tables",
]

AGENT_TABLE = "agents.csv"
DEFAULT_LOG_FOLDERS = ("~/negmas/logs/scml", "~/negmas/logs/tournaments")

# compiled visualization tables -> what the user loses without them
SECTION_TABLES = {
    "contracts": "contract charts and tables",
    "negotiations": "negotiation charts, tables and the negotiation network",
    "offers": "offer-level charts",
    "agent_stats": "per-agent time series",
    "product_stats": "per-product time series",
    "world_stats": "world-level time series",
}

PYTHON_EXAMPLE = """\
from scml.oneshot import SCML2024OneShotWorld
from scml_agents import get_agents

agents = get_agents(2024, track="oneshot", as_class=True)[:2]
world = SCML2024OneShotWorld(
    **SCML2024OneShotWorld.generate(agent_types=agents, n_steps=50),
    log_folder="~/negmas/logs/scml/my-world",
    log_stats_every=1,  # required: without it only agents.parquet is saved
)
world.run()
"""

CLI_EXAMPLE = """\
# a single world (saved under ~/negmas/logs/scml)
scml run2024 --steps 50 --oneshot

# a tournament (saved under ~/negmas/logs/tournaments)
scml tournament2024 --ttype oneshot --steps 50 --configs 2 --runs 1 \\
    --competitors "scml_agents.scml2024.oneshot.coyoteteam.group2.Group2;scml.oneshot.agents.GreedyOneShotAgent"

# then open the visualizer on the run
scmlv show ~/negmas/logs/scml/<world-name>
"""

LOG_LEVELS_MD = """\
| Setting | Values | What it changes |
|---|---|---|
| `log_stats_every` | `0` (default), `1`, `2`, ... | **Required for scml-vis.** Any value of 1 or more saves the stats, contracts, negotiations, breaches, `info.json` and `params.json` that the visualizer reads. With `0`, only `agents.parquet` is saved. |
| `saved_details_level` | `0` to `4` | Extra raw tables, not needed by scml-vis: `3` or more adds `simsteps`, `negs` and `actions` (offer-by-offer) tables. |
| `compact` / `no_logs` | `True` (default) / `False` | Python worlds: `compact=False, no_logs=False` turns on text logging. CLI: `--debug` instead of `--compact`. Neither changes the data scml-vis shows. |
| `log_negotiations`, `log_ufuns` | `True` / `False` | Detailed negotiation and utility-function logs. Only used when `compact=False` (CLI: `--log-negs`, `--log-ufuns` together with `--debug`). |
| `log_file_level`, `log_screen_level` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | Python logging levels for text logs only; they do not change what scml-vis can show. |
| `storage_format` | `parquet` (default), `csv`, `gzip` | File format of the saved tables. scml-vis reads all three. |

Worlds run with the `scml` command (`scml run2024`) and all tournaments (`scml tournament2024`) save
the full data in both `--compact` and `--debug` modes. Logging needs to be turned on only for worlds
you create in Python.
"""


@dataclass
class LogDiagnosis:
    """What a folder holds, in terms of data the visualizer can use."""

    folder: Path
    exists: bool = True
    is_tournament: bool = False
    has_world_stats: bool = False
    worlds_with_stats: int = 0
    worlds_without_stats: list[Path] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.is_tournament or self.has_world_stats or self.worlds_with_stats > 0

    @property
    def stats_not_logged(self) -> bool:
        """True when worlds ran but were not asked to save their statistics."""
        return bool(self.worlds_without_stats)

    def summary(self) -> str:
        """One paragraph (Markdown) explaining what was found."""
        f = f"`{self.folder}`"
        if not self.exists:
            return f"The folder {f} does not exist."
        if self.usable:
            if self.missing_optional:
                return (
                    f"{f} has visualization data, but these logs are missing: "
                    + ", ".join(f"`{_}`" for _ in self.missing_optional)
                    + "."
                )
            return f"{f} has all the logs the visualizer needs."
        if self.stats_not_logged:
            n = len(self.worlds_without_stats)
            what = "a world" if n == 1 else f"{n} worlds"
            return (
                f"{f} holds {what} that ran without saving statistics: only the agent list "
                f"(`agents.parquet` or `agents.csv`) was logged, so there is nothing to plot. "
                f"Run the world again with `log_stats_every=1`."
            )
        return (
            f"{f} contains no SCML world or tournament logs (no `stats` table and no "
            f"`{SCORES_FILE}` + `{ASSIGNED_CONFIGS_FILE}`)."
        )


def _world_dirs(folder: Path) -> list[Path]:
    """Folders under `folder` (itself included) that hold an agents table."""
    dirs = set()
    for pattern in ("agents.csv", "agents.parquet", "agents.csv.parquet", "agents.json"):
        dirs.update(p.parent for p in folder.glob(f"**/{pattern}"))
    return sorted(d for d in dirs if VISDATA_FOLDER not in d.parts)


def diagnose(folder: Path | str) -> LogDiagnosis:
    """Checks which SCML logs exist under `folder`."""
    folder = Path(folder).expanduser()
    if folder.name == VISDATA_FOLDER:
        folder = folder.parent
    d = LogDiagnosis(folder=folder)
    if not folder.exists():
        d.exists = False
        return d
    d.is_tournament = has_table(folder, SCORES_FILE) and (
        folder / ASSIGNED_CONFIGS_FILE
    ).exists()
    d.has_world_stats = has_table(folder, STATS_FILE)
    for w in _world_dirs(folder):
        if has_table(w, STATS_FILE):
            d.worlds_with_stats += 1
        else:
            d.worlds_without_stats.append(w)
    if d.has_world_stats:
        if not any(has_table(folder, c) for c in CONTRACTS_FILE):
            d.missing_optional.append("contracts")
        if not has_table(folder, NEGOTIATIONS_FILE):
            d.missing_optional.append("negotiations")
    return d


def missing_visdata_tables(visdata: Path) -> list[str]:
    """Compiled tables (from SECTION_TABLES) that are absent or empty."""
    visdata = Path(visdata)
    missing = []
    for name in SECTION_TABLES:
        p = visdata / f"{name}.csv"
        if not p.exists() or p.stat().st_size == 0:
            missing.append(name)
    return missing


def guide_markdown() -> str:
    """The full how-to-log guide as Markdown (used by the CLI)."""
    return (
        "## How to log data scml-vis can show\n\n"
        "### Worlds created in Python\n\n"
        f"```python\n{PYTHON_EXAMPLE}```\n\n"
        "### The scml command\n\n"
        f"```bash\n{CLI_EXAMPLE}```\n\n"
        "### Logging settings and levels\n\n"
        f"{LOG_LEVELS_MD}"
    )
