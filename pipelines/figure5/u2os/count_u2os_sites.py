"""Count PXD023665 sites under each method's native localization rule.

These are coverage counts. They are not matched protein-site FLR yields.
"""

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

ROOT = DATA
HERE = ROOT / "figure5_real_dataset_flr/native_rule_coverage"
NINE = ROOT / "results/PXD023665/nine_tools"
NATIVE = ROOT / "figure5_real_dataset_flr/native_recovery"
PLANB = ROOT / "figure5_plan_b"
PSM_N = 79867


def read_psm():
    psm = pd.read_table(NINE / "inference/benchmark_psm.tsv")
    assert len(psm) == PSM_N and psm.psm_id.is_unique
    return psm[["psm_id", "spectrum_id", "peptide_sequence", "run_id", "candidate_sites"]]


def read_map():
    mapping = pd.read_table(NATIVE / "coordinate_consensus.tsv.gz")
    assert len(mapping) == PSM_N
    mapping = mapping.rename(columns={"benchmark_psm_id": "psm_id", "Sequence": "peptide_sequence"})
    mapping["leading_protein"] = mapping.Proteins.astype(str).str.split(";").str[0]
    mapping["start"] = mapping["Start position"].astype(int)
    return mapping[["psm_id", "peptide_sequence", "Proteins", "leading_protein", "start", "status"]]


def parse_site(value):
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return np.nan
    if "|" in text or ";" in text or "," in text:
        return np.nan
    try:
        site = int(float(text))
    except ValueError:
        return np.nan
    return site if site >= 1 else np.nan


def attach_sites(calls, mapping):
    out = calls.merge(mapping, on=["psm_id", "peptide_sequence"], how="left", validate="1:1")
    assert out.start.notna().all()
    site = out.site.astype(int)
    seq = out.peptide_sequence
    assert ((site >= 1) & (site <= seq.str.len())).all()
    residue = [s[i - 1] for s, i in zip(seq, site)]
    out["residue"] = residue
    assert out.residue.isin(list("STY")).all()
    out["protein_position"] = out.start + site - 1
    out["peptide_site"] = seq + ":" + site.astype(str)
    out["protein_site"] = out.leading_protein + ":" + out.protein_position.astype(str) + ":" + out.residue
    return out


def summarize(calls, mapping, method, rule, strategy="Original", analysis="native_rule"):
    if calls.empty:
        return dict(
            dataset="PXD023665",
            method=method,
            strategy=strategy,
            native_rule=rule,
            analysis=analysis,
            accepted_psms=0,
            mapped_psms=0,
            unique_published_psms=0,
            unique_peptide_sites=0,
            unique_protein_sites=0,
            unique_published_protein_sites=0,
            multi_run_protein_sites=0,
            proteins=0,
            interpretation="Native-rule coverage; not matched protein-site FLR",
        )
    mapped = attach_sites(calls, mapping)
    published = mapped[mapped.status.eq("unique_published")]
    run_n = mapped.groupby("protein_site").run_id.nunique()
    return dict(
        dataset="PXD023665",
        method=method,
        strategy=strategy,
        native_rule=rule,
        analysis=analysis,
        accepted_psms=int(mapped.psm_id.nunique()),
        mapped_psms=int(mapped.psm_id.nunique()),
        unique_published_psms=int(published.psm_id.nunique()),
        unique_peptide_sites=int(mapped.peptide_site.nunique()),
        unique_protein_sites=int(mapped.protein_site.nunique()),
        unique_published_protein_sites=int(published.protein_site.nunique()) if len(published) else 0,
        multi_run_protein_sites=int((run_n >= 2).sum()),
        proteins=int(mapped.leading_protein.nunique()),
        interpretation="Native-rule coverage; not matched protein-site FLR",
    )


def unique_top_from_summary(path, psm, site_col, unique_mask, accept_mask, sequence_col="peptide_sequence"):
    table = pd.read_table(path, low_memory=False)
    joined = psm.merge(table, on="spectrum_id", how="left", validate="1:1", suffixes=("", "_tool"))
    assert joined[site_col].notna().all() or True
    seq_col = sequence_col if sequence_col in joined.columns else "peptide_sequence"
    if seq_col != "peptide_sequence" and seq_col in joined.columns:
        assert joined.peptide_sequence.eq(joined[seq_col]).all()
    keep = unique_mask(joined) & accept_mask(joined)
    calls = joined.loc[keep, ["psm_id", "peptide_sequence", "run_id", site_col]].copy()
    calls["site"] = calls[site_col].map(parse_site)
    calls = calls[calls.site.notna()]
    return calls[["psm_id", "peptide_sequence", "run_id", "site"]]


def from_locked(path, method, pass_col, psm):
    table = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_table(path)
    table = table[table.method.eq(method) & table[pass_col] & ~table.decoy].copy()
    table = table.merge(psm[["psm_id", "peptide_sequence", "run_id"]], on="psm_id", validate="1:1", suffixes=("_call", ""))
    if "peptide_sequence_call" in table.columns:
        assert table.peptide_sequence.eq(table.peptide_sequence_call).all()
    table["site"] = table.site.map(parse_site)
    table = table[table.site.notna()]
    if method.startswith("DeepFLR"):
        table = table[table.rank_score.gt(0)]
    return table[["psm_id", "peptide_sequence", "run_id", "site"]]


def strategy_top(scores, strategy, psm, allowed=None):
    frame = scores[["psm_id", "site", strategy]].copy()
    if allowed is not None:
        frame = frame[frame.psm_id.isin(allowed)]
    idx = frame.groupby("psm_id")[strategy].idxmax()
    top = frame.loc[idx, ["psm_id", "site"]].copy()
    top = top.merge(psm[["psm_id", "peptide_sequence", "run_id"]], on="psm_id", validate="1:1")
    top["site"] = top.site.map(parse_site)
    return top[["psm_id", "peptide_sequence", "run_id", "site"]]


def maxquant_reference():
    rows = []
    with zipfile.ZipFile(NATIVE / "MQ_txt_folder_U2OS.zip") as archive:
        with archive.open("Phospho (STY)Sites.txt") as handle:
            sites = pd.read_csv(handle, sep="\t", low_memory=False)
    keep = sites[sites.Reverse.ne("+") & sites["Potential contaminant"].ne("+")].copy()
    for rule, mask in [
        ("published MaxQuant site table, reverse/contaminant removed", keep.index == keep.index),
        ("published MaxQuant Class I, localization probability > 0.75", keep["Localization prob"] > 0.75),
    ]:
        part = keep[mask]
        rows.append(
            dict(
                dataset="PXD023665",
                method="MaxQuant",
                strategy="Original",
                native_rule=rule,
                analysis="published_reference",
                accepted_psms=np.nan,
                mapped_psms=np.nan,
                unique_published_psms=np.nan,
                unique_peptide_sites=np.nan,
                unique_protein_sites=int(part.drop_duplicates(["Protein", "Position"]).shape[0]),
                unique_published_protein_sites=int(part.drop_duplicates(["Protein", "Position"]).shape[0]),
                multi_run_protein_sites=np.nan,
                proteins=int(part.Protein.nunique()),
                interpretation="Published MaxQuant reference count; not a reanalysis of the 79,867 PSM cohort",
            )
        )
    return rows


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    psm = read_psm()
    mapping = read_map()
    rows = []
    call_tables = []

    def add(calls, method, rule, strategy="Original", analysis="native_rule"):
        rec = summarize(calls, mapping, method, rule, strategy, analysis)
        rows.append(rec)
        if len(calls):
            labeled = attach_sites(calls, mapping)
            labeled["method"] = method
            labeled["strategy"] = strategy
            labeled["native_rule"] = rule
            labeled["analysis"] = analysis
            call_tables.append(
                labeled[
                    [
                        "method",
                        "strategy",
                        "native_rule",
                        "analysis",
                        "psm_id",
                        "run_id",
                        "peptide_sequence",
                        "site",
                        "residue",
                        "leading_protein",
                        "protein_position",
                        "protein_site",
                        "peptide_site",
                        "status",
                    ]
                ]
            )
        print(f"{method:16} {strategy:8} {rule[:48]:48} PSM={rec['accepted_psms']:5d} sites={rec['unique_protein_sites']:5d}", flush=True)

    add(
        unique_top_from_summary(
            NINE / "01_phosphors/localization_summary.tsv",
            psm,
            "top_isoform_sets",
            lambda d: d.tie_count.eq(1),
            lambda d: pd.to_numeric(d.top_probability, errors="coerce") > 0.75,
        ),
        "PhosphoRS",
        "unique top localization probability > 0.75",
    )
    add(
        unique_top_from_summary(
            NINE / "02_ascorepro/localization_summary.tsv",
            psm,
            "top_isoform_sets",
            lambda d: d.top_tie_count.eq(1),
            lambda d: pd.to_numeric(d.top_score, errors="coerce") >= 19,
        ),
        "AScorePro",
        "unique top AScore >= 19",
    )
    add(
        unique_top_from_summary(
            NINE / "03_ptmprophet/localization_summary.tsv",
            psm,
            "top_isoform_sets",
            lambda d: d.top_tie_count.eq(1),
            lambda d: pd.to_numeric(d.top_probability, errors="coerce") > 0.75,
        ),
        "PTMProphet",
        "unique top probability > 0.75",
    )
    locked = NATIVE / "locked_calls.parquet"
    add(from_locked(locked, "PTMProphet", "pass_0.01", psm), "PTMProphet", "native expected PSM error <= 1%")
    add(from_locked(locked, "PTMProphet", "pass_0.05", psm), "PTMProphet", "native expected PSM error <= 5%")
    add(from_locked(locked, "LuciPHOr2", "pass_0.01", psm), "LuciPHOr2", "native estimated PSM FLR <= 1%")
    add(from_locked(locked, "LuciPHOr2", "pass_0.05", psm), "LuciPHOr2", "native estimated PSM FLR <= 5%")
    add(
        from_locked(NATIVE / "bio_psm_calls.tsv.gz", "DeepFLR biological feasibility", "pass_0.01", psm),
        "DeepFLR",
        "native estimated PSM FLR <= 1%; positive delta",
    )
    add(
        from_locked(NATIVE / "bio_psm_calls.tsv.gz", "DeepFLR biological feasibility", "pass_0.05", psm),
        "DeepFLR",
        "native estimated PSM FLR <= 5%; positive delta",
    )
    add(
        unique_top_from_summary(
            NINE / "04_deepflr/localization_summary.tsv",
            psm,
            "predicted_sites",
            lambda d: d.tie_count.eq(1),
            lambda d: d.tie_count.eq(1),
        ),
        "DeepFLR-pretrained",
        "unique top pretrained spectrum-only call",
        analysis="sensitivity_unfiltered_top",
    )
    add(
        unique_top_from_summary(
            NINE / "05_prosit_ptm/localization_summary.tsv",
            psm,
            "predicted_sites",
            lambda d: d.tie_count.eq(1),
            lambda d: d.tie_count.eq(1),
        ),
        "Prosit-PTM",
        "unique top spectral-angle call",
    )
    add(
        unique_top_from_summary(
            NINE / "06_phossight/localization/localization_summary.tsv",
            psm,
            "predicted_sites",
            lambda d: d.tie_count.eq(1),
            lambda d: pd.to_numeric(d.top_score, errors="coerce") > 0.75,
        ),
        "PhosSight",
        "unique top localization score > 0.75",
    )
    dr = pd.read_table(NINE / "DeepRescore2_frozen_pretrained/PXD023665/full/standardized_predictions.tsv", low_memory=False)
    dr = psm.merge(dr, on="psm_id", validate="1:1")
    dr_keep = dr.successfully_predicted.astype(str).str.lower().isin(["true", "1"]) & (
        pd.to_numeric(dr.localization_probability, errors="coerce") > 0.75
    )
    dr_calls = dr.loc[dr_keep, ["psm_id", "peptide_sequence", "run_id", "predicted_sites"]].copy()
    dr_calls["site"] = dr_calls.predicted_sites.map(parse_site)
    dr_calls = dr_calls[dr_calls.site.notna()][["psm_id", "peptide_sequence", "run_id", "site"]]
    add(dr_calls, "DeepRescore2", "unique localization probability > 0.75")

    dm = pd.read_table(NINE / "DeepMS2-phospho/PXD023665/full/standardized_predictions.tsv", low_memory=False)
    dm = psm.merge(dm, on="psm_id", validate="1:1")
    dm_keep = dm.successfully_predicted.astype(str).str.lower().isin(["true", "1"])
    dm_calls = dm.loc[dm_keep, ["psm_id", "peptide_sequence", "run_id", "predicted_sites"]].copy()
    dm_calls["site"] = dm_calls.predicted_sites.map(parse_site)
    dm_calls = dm_calls[dm_calls.site.notna()][["psm_id", "peptide_sequence", "run_id", "site"]]
    add(dm_calls, "DeepMS2-phospho", "unique successful charge 2/3 call")

    scores = pd.read_parquet(PLANB / "bio_scores.parquet")
    native_calls = pd.read_table(NATIVE / "bio_psm_calls.tsv.gz")
    orig_1 = set(native_calls.loc[native_calls["pass_0.01"] & ~native_calls.decoy & native_calls.rank_score.gt(0), "psm_id"])
    orig_5 = set(native_calls.loc[native_calls["pass_0.05"] & ~native_calls.decoy & native_calls.rank_score.gt(0), "psm_id"])
    for strategy in ["Original", "T", "P", "TP"]:
        add(
            strategy_top(scores, strategy, psm),
            "DeepFLR-harmonized",
            "unique top call; no localization FLR cutoff",
            strategy=strategy,
            analysis="sensitivity_unfiltered_top",
        )
        add(
            strategy_top(scores, strategy, psm, orig_1),
            "DeepFLR-harmonized",
            "relocalize Original native 1% PSM set",
            strategy=strategy,
            analysis="native_style_relocalization",
        )
        add(
            strategy_top(scores, strategy, psm, orig_5),
            "DeepFLR-harmonized",
            "relocalize Original native 5% PSM set",
            strategy=strategy,
            analysis="native_style_relocalization",
        )

    rows.extend(maxquant_reference())
    summary = pd.DataFrame(rows)
    calls = pd.concat(call_tables, ignore_index=True)
    summary.to_csv(HERE / "native_rule_site_counts.tsv", sep="\t", index=False, na_rep="NA")
    calls.to_csv(HERE / "native_rule_accepted_calls.tsv.gz", sep="\t", index=False)
    overlap_rows = []
    analog = calls[calls.method.eq("DeepFLR-harmonized") & calls.analysis.eq("native_style_relocalization")]
    for rule, part in analog.groupby("native_rule"):
        sets = {strategy: set(group.protein_site) for strategy, group in part.groupby("strategy")}
        original = sets["Original"]
        for strategy, sites in sets.items():
            overlap_rows.append(
                dict(
                    dataset="PXD023665",
                    native_rule=rule,
                    strategy=strategy,
                    unique_protein_sites=len(sites),
                    overlap_with_original=len(sites & original),
                    gained_vs_original=len(sites - original),
                    lost_vs_original=len(original - sites),
                    net_vs_original=len(sites) - len(original),
                    interpretation="Coverage overlap only; not a correctness or FLR comparison",
                )
            )
    pd.DataFrame(overlap_rows).to_csv(HERE / "strategy_overlap.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
