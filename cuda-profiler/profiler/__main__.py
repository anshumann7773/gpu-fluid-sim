"""python -m profiler run -- build/slow"""
import argparse

from .record import MODES, record


def main():
    parser = argparse.ArgumentParser(prog="python -m profiler", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="record a program and explain it")
    run.add_argument("--out", default="profile", help="folder for the results")
    run.add_argument("--only", choices=MODES, action="append", help="measure in this way only")
    run.add_argument("command", nargs="+", help="the program and its arguments, after --")
    options = parser.parse_args()
    record(options.command, options.out, options.only or MODES)


if __name__ == "__main__":
    main()
