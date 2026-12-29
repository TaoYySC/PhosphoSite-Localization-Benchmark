"""Rebuild Figure 3 from immutable peak and fragment exports."""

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
import hashlib
import numpy as np
import pandas as pd
import pyarrow

OUT = DATA / "results/manuscript_figures/main/Figure34_PNG/focused/figure3_v2"
MAIN = DATA / "results/manuscript_figures/main"
FIG34 = MAIN / "Figure34_PNG"
A = MAIN / 'Figure3A_Theoretical_Fragment_Information'
B = MAIN / 'Figure3B_Independent_Predicted_Spectrum_Information/v20261214_formal/evidence_exports'
C = MAIN / 'Figure3C_Independent_Experimental_Evidence_Recovery/v20261214_formal/evidence_exports'
U = MAIN / 'Figure3_Unified_Scientific_Analysis/evidence_data/cohort.parquet'
OLD = FIG34 / 'focused/sources/psm.parquet'
MODELS = ['pDeep3', 'DeepFLR', 'DeepMS2']
SHIFTS = [-10, -5, 5, 10, -.23, .23, -.37, .37]
SETTINGS = [('reference', 10, .02), ('top5', 5, .02), ('top20', 20, .02),
            ('tol01', 10, .01), ('tol03', 10, .03)]
SEED = 20261214
K = 'psm_id'


def predfile(model):
    return B / f'{model}_native_and_enhanced_mass_nodes.parquet'


def lookup(path, columns, filters=None):
    table = pd.read_parquet(path, columns=[K, *columns], filters=filters)
    arrays = [table[c].to_numpy() for c in columns]
    return {key: tuple(a[idx] for a in arrays) for key, idx in table.groupby(K, sort=False).indices.items()}


def sorted_nodes(mz, mask, *arrays):
    order = np.argsort(mz, kind='stable')
    return mz[order], mask[order].astype(np.int64), *(a[order] for a in arrays)


def match(peaks, mz, mask, tol=.02, shift=0):
    mass = mz + shift if shift else mz
    lo = mass.searchsorted(peaks - tol)
    hi = mass.searchsorted(peaks + tol, 'right')
    result = np.zeros(len(peaks), dtype=np.int64)
    valid = hi > lo
    result[valid] = mask[lo[valid]]
    for i in np.flatnonzero(hi - lo > 1):
        result[i] = np.bitwise_or.reduce(mask[lo[i]:hi[i]])
    return result


def state(base, theory, pred, keep):
    full = np.stack([base, base | theory, base | pred, base | theory | pred])
    return np.concatenate([np.where(keep, full, 0), full])


def measures(masks, bits, true):
    present = (masks[:, :, None] & bits) != 0
    different = np.count_nonzero(present != present[:, :, [true]], axis=1)
    other = np.arange(len(bits)) != true
    counts = present.sum(axis=1)
    gaps = counts[:, true] - counts[:, other].max(axis=1)
    return (different[:, other] > 0).all(axis=1), gaps, different, counts


def standard_mass(mz, standard):
    lo = standard.searchsorted(mz - 1e-6)
    hi = standard.searchsorted(mz + 1e-6, 'right')
    return hi > lo


def union_nodes(parts):
    mz, masks = sorted_nodes(*(np.concatenate(s) for s in zip(*parts)))
    if not len(mz):
        return mz, masks
    anchors = [0]
    for i in range(1, len(mz)):
        if mz[i] - mz[anchors[-1]] > 1e-6:
            anchors.append(i)
    return mz[anchors], np.bitwise_or.reduceat(masks, anchors)


def encode(flags, gaps):
    return {f'{name}{i}': int(values[i]) for name, values in [('u', flags), ('gap', gaps)] for i in range(8)}


def alignment(mz, peaks, intensity):
    if not len(peaks):
        return np.full(len(mz), -1), np.zeros(len(mz))
    idx = peaks.searchsorted(mz)
    left, right = np.maximum(0, idx - 1), np.minimum(len(peaks) - 1, idx)
    ix = np.where(abs(mz - peaks[left]) <= abs(mz - peaks[right]), left, right)
    matched = abs(mz - peaks[ix]) <= .02
    return np.where(matched, ix, -1), np.where(matched, intensity[ix], 0.)


def intensity_pair(meta, pair_info, mz, mask, prediction, isolated, aligned_id, observed, indices, rng):
    true, alt = indices
    shared = ((mask & (1 << true)) != 0) & ((mask & (1 << alt)) != 0)
    common = shared & (prediction[:, true] > 0) & (prediction[:, alt] > 0)
    support = common & isolated
    ids = np.flatnonzero(support)
    obs = observed[ids]
    pair = dict(meta, **pair_info, n_joint_positive=int(common.sum()), n_support=len(ids),
                n_observed=int(np.count_nonzero(obs)), delta=np.nan, shuffle32=np.nan,
                shuffle1000=np.nan, uniform=np.nan, direction=None)
    if common.sum() < 2:
        pair['reason'] = 'fewer_than_two_joint_positive'
    elif len(ids) < 2:
        pair['reason'] = 'fewer_than_two_after_mass_conflict_filter'
    elif not np.linalg.norm(obs):
        pair['reason'] = 'no_nonzero_experimental_alignment'
    else:
        active = aligned_id[ids] >= 0
        if len(np.unique(aligned_id[ids][active])) != active.sum():
            raise ValueError('Reuse of experimental peak within isolated support')
        obs = obs / np.linalg.norm(obs)
        profiles = prediction[ids][:, [true, alt]]
        profile_delta = (profiles / np.linalg.norm(profiles, axis=0)) @ np.array([1., -1.])
        delta = float(obs @ profile_delta)
        permutations = rng.permuted(np.broadcast_to(np.arange(len(ids)), (1000, len(ids))), axis=1)
        control = (profile_delta[permutations] * obs).sum(axis=1)
        pair.update(reason='eligible', delta=delta, shuffle32=control[:32].mean(),
                    shuffle1000=control.mean(), uniform=0.,
                    direction='tie' if abs(delta) <= 1e-12 else ('truth_leads' if delta > 0 else 'competitor_leads'),
                    support_mz=mz[ids].tolist(), support_peak_ids=aligned_id[ids].tolist(),
                    support_exp=observed[ids].tolist(), support_truth=profiles[:, 0].tolist(),
                    support_competitor=profiles[:, 1].tolist())
    return pair


def matching_annotations(peak, tables):
    explanations = []
    for source, (mass, mask, *labels) in tables.items():
        lo = mass.searchsorted(peak - .02)
        hi = mass.searchsorted(peak + .02, 'right')
        for i in range(lo, hi):
            explanations.append(dict(source=source, theoretical_mz=float(mass[i]),
                                     mask=int(mask[i]), mass_error=float(peak - mass[i]),
                                     annotation=str(labels[0][i]) if labels else 'standard b/y' if source == 'B' else 'predicted fragment m/z'))
    return explanations


def main():
    import json
    cohort = pd.read_parquet(U).set_index(K)
    experimental = pd.read_parquet(C / 'cohort.parquet').set_index(K)
    theory_meta = pd.read_parquet(A / 'tables/held_out_features.parquet').set_index(K)
    reference = pd.read_parquet(OLD).query("model == 'pDeep3' and layer == 'raw'").set_index('id')
    assert len(cohort) == len(reference) == 9803 and cohort.index.is_unique and reference.index.is_unique
    assert set(cohort.index) == set(experimental.index) == set(theory_meta.index) == set(reference.index)
    for other in [experimental, theory_meta]:
        for col in ['dataset', 'group', 'leakage_cluster', 'candidate_sites', 'true_position', 'query_peak_count']:
            assert np.array_equal(cohort[col].astype(str), other.loc[cohort.index, col].astype(str)), col
    for col, ref_col in [('dataset', 'dataset'), ('group', 'group'), ('leakage_cluster', 'cluster')]:
        assert np.array_equal(cohort[col], reference.loc[cohort.index, ref_col])
    peaks = lookup(C/'peaks', ['peak_id', 'mz', 'intensity', 'depth'])
    standard = lookup(C/'nodes', ['mz', 'mask'])
    families = lookup(A/'audit/unique_mass_nodes.parquet', ['mz', 'candidate_mask', 'channels'])
    pred = {}
    for model in MODELS:
        columns = ['mz', 'potential_candidate_mask', 'represented', 'candidate_order']
        if model == 'pDeep3':
            columns += ['candidate_intensities', 'nearest_query_peak_id', 'nearest_experimental_intensity']
        pred[model] = lookup(predfile(model), columns, filters=[('layer', '==', 'raw')])
    common = set.intersection(*(set(p) for p in pred.values()))
    assert len(common) == 3090 and set(pred['pDeep3']) == set(cohort.index) == set(peaks) == set(standard)
    rng = np.random.default_rng(SEED)
    status, legacy, sensitivity, shifts, traces, lost_pairs, audit = [], [], [], [], [], [], []
    intensity_rows, case_pool, directions = [], [], []
    empty = np.array([], dtype=float), np.array([], dtype=np.int64), np.array([], dtype=str)
    for n, r in enumerate(cohort.sort_index().itertuples()):
        pid = r.Index
        sites = r.candidate_sites.split(';')
        bits = 1 << np.arange(len(sites), dtype=np.int64)
        true = sites.index(str(r.true_position))
        others = np.flatnonzero(np.arange(len(bits)) != true)
        meta = dict(dataset=r.dataset, id=pid, cluster=r.leakage_cluster, group=r.group)
        peak_id, x, y, depth = peaks[pid]
        assert np.array_equal(peak_id, np.arange(r.query_peak_count)) and (np.diff(x) >= 0).all()
        assert np.isfinite(y).all() and (y >= 0).all() and len(sites) == int(r.candidate_count) < 63
        lower, upper = x.searchsorted(x-35), x.searchsorted(x+35, 'right')
        ranks = np.array([1 + (y[a:b] > v).sum() for a, b, v in zip(lower, upper, y)])
        assert np.array_equal(depth, ranks <= 10)
        byl = sorted_nodes(*standard[pid])
        thl = sorted_nodes(*families.get(pid, empty))
        p_mz, p_mask, p_rep, p_order, p_iv, p_id, p_exp = sorted_nodes(*pred['pDeep3'][pid])
        assert (p_order == r.candidate_sites).all()
        p_iv = np.vstack(p_iv)
        assert p_iv.shape == (len(p_mz), len(sites)) and np.isfinite(p_iv).all()
        assert np.array_equal(p_rep, (p_iv > 0).any(axis=1))
        for mask in [byl[1], thl[1], p_mask]:
            assert ((mask > 0) & (mask <= bits.sum())).all()
        pl = p_mz[p_rep], p_mask[p_rep]
        b, t, p = (match(x, *part[:2]) for part in [byl, thl, pl])
        z = state(b, t, p, depth)
        flags, gaps, diff, counts = measures(z, bits, true)
        assert (flags[:4] <= flags[4:]).all()
        old = measures(state(b, t, match(x, p_mz, p_mask), depth), bits, true)
        assert all(reference.loc[pid, key] == value for key, value in encode(flags, gaps).items()), pid
        row_old = encode(*old[:2])
        assert all(reference.loc[pid, k] == v for k, v in row_old.items() if int(k[-1]) in (0, 1, 4, 5)), pid
        audit.append(dict(meta, candidate_order_verified=True, true_position_verified=True,
                          peak_id_verified=True, depth_verified=True, legacy_state_verified=all(reference.loc[pid, k] == v for k, v in row_old.items() if k.startswith("u")),
                          legacy_gap_verified=all(reference.loc[pid, k] == v for k, v in row_old.items() if k.startswith("gap")), peak_count=len(x), n_pred_nodes=len(p_rep),
                          n_positive_pred_nodes=int(p_rep.sum()), common=pid in common))
        status.append(dict(meta, true_position=sites[true], candidate_order=r.candidate_sites,
                           spectrum_id=r.spectrum_id, peptide=r.peptide_sequence,
                           zero_theory=r.theoretical_sdi_count == 0, common=pid in common,
                           **encode(flags, gaps)))
        legacy.append(dict(meta, **row_old))
        for name, rank, tol in SETTINGS:
            if name == 'reference':
                continue
            bb, tt, pp = (match(x, *part[:2], tol=tol) for part in [byl, thl, pl]) if tol != .02 else (b,t,p)
            zz, gg, *_ = measures(state(bb, tt, pp, ranks <= rank), bits, true)
            sensitivity.append(dict(meta, setting=name, model='pDeep3', common=pid in common, **encode(zz, gg)))
        if pid in common:
            for model in MODELS[1:]:
                mm, pm, represented, order = sorted_nodes(*pred[model][pid])
                assert (order == r.candidate_sites).all() and ((pm > 0) & (pm <= bits.sum())).all()
                zz, gg, *_ = measures(state(b, t, match(x, mm[represented], pm[represented]), depth), bits, true)
                sensitivity.append(dict(meta, setting='reference', model=model, common=True, **encode(zz, gg)))
        # Freeze the true baseline. Shift added masses only on retained peaks.
        add_t = ~standard_mass(thl[0], byl[0])
        add_p = ~standard_mass(pl[0], byl[0])
        cumulative = np.zeros_like(counts, dtype=float)
        for shift in SHIFTS:
            s_b, s_t, s_p = [match(x, *part[:2], shift=shift) for part in [byl, thl, pl]]
            t_only = match(x, thl[0][add_t], thl[1][add_t], shift=shift)
            p_only = match(x, pl[0][add_p], pl[1][add_p], shift=shift)
            old_peak = state(b, t_only, p_only, depth)[:4]
            new_peak = state(s_b, s_t, s_p, depth)[4:]
            ctrl = np.concatenate([old_peak, np.where(depth, old_peak, new_peak)])
            ff, gg, _, cc = measures(ctrl, bits, true)
            assert ff[0] == flags[0] and gg[0] == gaps[0]
            shifts.append(dict(meta, shift=shift, **encode(ff, gg)))
            if abs(shift) >= 5:
                cumulative += cc / 4
        for code in np.flatnonzero(flags & ~flags[0]):
            if not code:
                continue
            present = (z[code][:, None] & bits) != 0
            baseline = (z[0][:, None] & bits) != 0
            added = present & ~baseline
            assert not (baseline & ~present).any()
            gain_old, gain_new = added[depth].sum(0), added[~depth].sum(0)
            unique_mz, unique_masks = union_nodes([byl[:2]] + ([thl[:2]] if code & 1 else []) + ([pl] if code & 2 else []))
            in_range = (unique_mz >= x[0]) & (unique_mz <= x[-1])
            denom = ((unique_masks[in_range, None] & bits) != 0).sum(0)
            net = gain_old + gain_new
            assert np.array_equal(net, counts[code] - counts[0])
            assert np.array_equal((present[:, true, None] & ~present).sum(0) - (~present[:, true, None] & present).sum(0), counts[code,true] - counts[code])
            for i, site in enumerate(sites):
                directions.append(dict(meta, code=int(code), candidate=site, truth=i == true,
                                       peak_count=int(counts[code,i]), baseline_peak_count=int(counts[0,i]),
                                       new_on_retained_peak=int(gain_old[i]), restored_physical_peak=int(gain_new[i]),
                                       new_matches=int(net[i]), mass_node_count=int(denom[i]),
                                       mz_min=float(x[0]), mz_max=float(x[-1]),
                                       background_mean=float(cumulative[code,i]),
                                       per_mass_node=counts[code,i]/denom[i] if denom[i] else np.nan,
                                       background_corrected=counts[code,i] - cumulative[code,i]))
        lost = not flags[0] and flags[[1,2,4]].any() and not flags[7]
        relevant = others[(diff[0,others] == 0) | (diff[7,others] == 0)]
        if len(relevant):
            near, observed = alignment(p_mz, x, y)
            # The export uses nearest peaks. Replay and audit the same frozen query indices.
            assert np.array_equal(near, p_id) and np.allclose(observed, p_exp, rtol=1e-6, atol=1e-12), pid
            isolated = np.ones(len(p_mz), dtype=bool)
            close = np.diff(p_mz) <= .04
            isolated[:-1] &= ~close
            isolated[1:] &= ~close
        tables = dict(B=byl, T=thl, P=pl)
        for j in others:
            pair = dict(candidate_A=sites[true], candidate_B=sites[j])
            pair_bits = int(bits[true] | bits[j])
            distinguished = lambda v: ((v & pair_bits) == bits[true]) | ((v & pair_bits) == bits[j])
            recovered = [code for code in (1,2,4) if flags[code] and diff[code,j] > 0]
            if diff[0,j] == 0 and recovered:
                case_pool.append(dict(meta, **pair, candidate_count=len(sites), peptide=r.peptide_sequence,
                                      spectrum_id=r.spectrum_id, eligible_mask=sum(recovered),
                                      **{f'D{code}': int(diff[code,j]) for code in (1,2,4)}))
            losing = lost and diff[7,j] == 0
            if losing:
                assert recovered
                source_d = [int(distinguished(s).sum()) for s in [b, t, p]]
                lost_pairs.append(dict(meta, **pair, D0=int(diff[0,j]), D7=int(diff[7,j]),
                                       **{f'D{code}': int(diff[code,j]) for code in range(1,7)},
                                       D_B_label=source_d[0], D_T_label=source_d[1], D_P_label=source_d[2],
                                       label_distinguishes=any(source_d)))
                # Each single-to-joint XOR loss must be a shared peak after union.
                for code in recovered:
                    diagnostic = np.flatnonzero(distinguished(z[code]))
                    assert len(diagnostic) == diff[code,j]
                    assert np.all((z[7,diagnostic] & pair_bits) == pair_bits)
                    for i in diagnostic:
                        missing_bit = pair_bits & ~int(z[code,i])
                        sources = [s for tag, s, mask in [(1,'T',t[i]), (2,'P',p[i])] if not code & tag and mask & missing_bit]
                        assert sources
                        keep_sources = dict(B=int(b[i]), T=int(t[i]), P=int(p[i]))
                        traces.append(dict(meta, **pair, single_code=code, peak_id=int(i), mz=float(x[i]),
                                           intensity=float(y[i]), local_rank=int(ranks[i]), top10=bool(depth[i]),
                                           mask_before=int(z[code,i]), mask_after=int(z[7,i]),
                                           pair_mask_before=int(z[code,i] & pair_bits), pair_mask_after=pair_bits,
                                           direction_before='truth_only' if z[code,i] & bits[true] else 'competitor_only',
                                           missing_candidate=sites[j] if missing_bit == bits[j] else sites[true],
                                           new_explanation_sources=';'.join(sources), **keep_sources,
                                           matches=json.dumps(matching_annotations(x[i], tables), ensure_ascii=False)))
            if diff[0,j] == 0 or diff[7,j] == 0:
                intensity_rows.append(intensity_pair(meta, dict(pair, loss_pair=losing,
                    baseline_unresolved=diff[0,j] == 0, tpe_unresolved=diff[7,j] == 0),
                    p_mz, p_mask, p_iv, isolated, near, observed, (true,j), rng))
        if (n+1) % 1000 == 0:
            print('Reconstructed', n+1, 'PSMs', flush=True)
    outputs = dict(psm_state=status, legacy_replay=legacy, sensitivity_psm=sensitivity,
                   shift_psm=shifts, d_peak_trace=traces, d_candidate_pairs=lost_pairs,
                   audit_psm=audit, e_pairs=intensity_rows, a_eligible_pairs=case_pool,
                   f_candidate_counts=directions)
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_parquet(OUT/f'{name}.parquet', index=False)
    files = [U, OLD, A/'audit/unique_mass_nodes.parquet', A/'tables/held_out_features.parquet', C/'cohort.parquet',
             *sorted((C/'peaks').glob('*.parquet')), *sorted((C/'nodes').glob('*.parquet')),
             *(predfile(model) for model in MODELS)]
    manifest = [dict(path=str(path.relative_to(MAIN)), bytes=path.stat().st_size,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in files]
    pd.DataFrame(manifest).to_csv(OUT/'input_manifest.csv', index=False)
    print('Done', np.__version__, pd.__version__, pyarrow.__version__, flush=True)


if __name__ == '__main__':
    main()
