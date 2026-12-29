"""Unified Phase 0–6 preprocess for the eight synthetic DDA datasets."""

EIGHT_DATASETS = (
    "PXD004573",
    "PXD006722",
    "PXD007058",
    "PXD008707",
    "PXD013210",
    "PXD014525",
    "PXD028601",
    "PXD000759",
)

NINE_METHODS = (
    "ascorepro",
    "phosphors",
    "ptmprophet",
    "luciphor2",
    "deepflr",
    "phossight",
    "deepms2",
    "deeprescore2",
    "andromeda",
)

MATERIALIZE_METHODS_NO_PROSIT = "phosphors,ascorepro,ptmprophet,deepflr,phossight"
# Extended methods are prepared by prepare_extended_methods.py (not materialize_tool_inputs).
EXTENDED_METHODS = "luciphor2,deepms2,deeprescore2,maxquant"
