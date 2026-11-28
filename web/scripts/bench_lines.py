"""Print the lines `jabara bench` prints for a bench report file, as JSON, for the viewer's unit test.

The viewer must show the same throughput strings as the command line, so the test takes them from the library's own
formatter. Run from the repository root:
    uv run python web/scripts/bench_lines.py web/public/data/bench-synthetic.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jabara.bench import BenchReport
from jabara.cli import _row_line


def main(path: str) -> None:
    report = BenchReport.model_validate_json(Path(path).read_text())
    print(json.dumps([{"candidate": r.candidate, "role": r.role, "line": _row_line(r)} for r in report.rows]))


if __name__ == "__main__":
    main(sys.argv[1])
