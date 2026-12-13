"""Source-data root for paper graphics. A clean checkout uses the release bundle."""

import os
from pathlib import Path

FIG = Path(__file__).resolve().parents[1]
DATA = Path(
    os.environ.get(
        "PERTRAKE_FIGURE_DATA",
        (
            FIG / "source_data"
            if (FIG / "source_data" / "cluster_bootstrap_pertrake.json").is_file()
            else FIG / "data"
        ),
    )
)
