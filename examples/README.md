# Quick start

This example parses phosphopeptide notation and checks site validity. It does
not need spectra, method outputs or `PHOSLOC_DATA`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python examples/run_quickstart.py
```

The input strings are in `examples/input/notation.txt`. The expected parser
output is in `examples/expected_output/notation.txt`.
