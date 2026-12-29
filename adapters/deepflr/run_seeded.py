#!/usr/bin/env python
import argparse
import random
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Run an upstream Python script after fixing its random seed."
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    random.seed(args.seed)
    try:
        import numpy as np

        np.random.seed(args.seed)
    except ImportError:
        pass

    sys.argv = [args.script] + args.script_args
    runpy.run_path(args.script, run_name="__main__")


if __name__ == "__main__":
    main()

