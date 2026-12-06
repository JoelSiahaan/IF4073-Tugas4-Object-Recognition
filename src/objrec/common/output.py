from __future__ import annotations

import sys


def log(tag: str, message: str, *, err: bool | None = None) -> None:
    if err is None:
        err = tag.split()[0] in ("ERROR", "FATAL", "WARN")
    print(f"[{tag}] {message}", file=sys.stderr if err else sys.stdout)


def print_table(title: str, headers: list[str], rows: list[list[object]]) -> None:
    all_rows = [tuple(str(c) for c in r) for r in [headers, *rows]]
    widths = [max(len(c) for c in col) for col in zip(*all_rows)]

    def fmt(row: tuple[str, ...]) -> str:
        return " | ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip()

    print(f">>> {title}:")
    print(fmt(all_rows[0]))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for row in all_rows[1:]:
        print(fmt(row))
