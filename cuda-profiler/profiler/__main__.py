"""Records what a CUDA program does and explains why each kernel is slow."""
import argparse
import shlex
from pathlib import Path

from .load import load
from .record import MODES, record
from .report import as_page, as_text, compare


def main():
    parser = argparse.ArgumentParser(prog="python -m profiler", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="record a program and explain it")
    run.add_argument("--out", default="profile", help="folder for the results")
    run.add_argument("--only", choices=MODES, action="append", help="measure in this way only")
    run.add_argument("command", nargs="+", help="the program and its arguments, after --")
    show = commands.add_parser("show", help="explain an earlier recording again")
    show.add_argument("folder")
    difference = commands.add_parser("compare", help="what became faster between two recordings")
    difference.add_argument("before")
    difference.add_argument("after")
    options = parser.parse_args()

    if options.action == "compare":
        print(compare(load(options.before), load(options.after)))
        return
    if options.action == "run":
        folder = Path(options.out)
        record(options.command, folder, options.only or MODES)
        (folder / "command.txt").write_text(shlex.join(options.command))
    else:
        folder = Path(options.folder)
    recording = load(folder)
    print(as_text(recording))
    command = folder / "command.txt"
    page = folder / "report.html"
    page.write_text(as_page(recording, command.read_text() if command.exists() else folder.name))
    print(f"\nDetails: {page}")


if __name__ == "__main__":
    main()
