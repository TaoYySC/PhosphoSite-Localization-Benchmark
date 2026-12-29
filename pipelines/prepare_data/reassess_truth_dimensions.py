#!/usr/bin/env python3
"""T1/T2/T3 truth validity is independent of four downstream validation axes."""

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

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(CODE / "pipelines/run_localizers"))
from pipelines.run_localizers.recover_source_chains import ROOT, OUT, OLD, MAP, Workbook, notation
from pipelines.run_localizers.verification_common import DATASETS, read_tsv, save, js, freeze_for, positions


def workbook_records(path, sheet):
    w = Workbook(path)
    try:
        it = w.rows(sheet)
        _, header = next(it)
        for row, values in it:
            yield row, dict(zip(header, values))
    finally:
        w.close()


def ispi_design():
    ds = "PXD031171"
    path = ROOT / f"data/{ds}/reference/41592_2022_1638_MOESM4_ESM.xlsx"
    run_path = path.with_name("41592_2022_1638_MOESM6_ESM.xlsx")
    design = {}
    for rn, r in workbook_records(path, "iSPI Amino Acid Sequence"):
        design[str(r["ID"])] = (str(r["Subpool ID"]), r["Phosphosite Amino Acid Sequence (s=phosphoserine)"], rn)
    runs = {r["Raw File"] + ".raw": (str(r["Subpool"]), rn) for rn,r in workbook_records(run_path, "Sheet1")}
    wanted = {r["peptide_sequence"] for r in read_tsv(freeze_for(ds))}
    refs = defaultdict(lambda: defaultdict(list))
    reference = ROOT / f"data/{ds}/ground_truth/literature_round2/author_tryptic_design_reference.tsv.gz"
    import csv
    with gzip.open(reference, "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            seq, sites, _ = notation(r["Tryptic_seq"], "hash")
            if seq not in wanted or r["is_phos"] != "True" or len(sites) != 1:
                continue
            pool, parent, source_row = design[r["ID"]]
            if pool != r["Subpool_ID"] or parent != r["Library_seq"]:
                raise ValueError("author tryptic reference disagrees with original independent design")
            for m in re.finditer("(?=" + re.escape(seq) + ")", parent.upper()):
                actual = tuple(i - m.start() for i,c in enumerate(parent,1) if c=="s" and m.start()<i<=m.start()+len(seq))
                if tuple(sites) == actual:
                    refs[(pool,seq)][actual].append(dict(design_id=r["ID"], source_row=source_row, rds_row=r["rds_row_0based"]))
    return refs, runs, [str(path),str(run_path),str(reference)]


def direct_library_design():
    """T3 uses independent full members and the original synthetic direct sample.

    An additional author PIN for this exact scan is corroboration, not a
    necessary independent truth label, when the benchmark already has a real
    q<0.01 identification at that sequence/charge/spectrum.
    """
    ds="PXD000759"
    seed_path=ROOT/"data/PXD000138/41587_2013_BFnbt2585_MOESM13_ESM.xlsx"
    w=Workbook(seed_path);seeds={}
    for rn,v in w.rows("Seed_Peptides"):
        if rn>2:
            lib=int(v[0]);seeds[f"IPI:{chr(65+(lib-1)//12)}{(lib-1)%12+1}"]=dict(length=int(v[3]),site=int(v[2]),lib=lib,row=rn,notation=v[1])
    w.close()
    wanted={p["peptide_sequence"] for p in read_tsv(freeze_for(ds))}
    refs=defaultdict(lambda:defaultdict(list))
    fasta=ROOT/"data/PXD000138/009606_IPI_v3_72_with_P_Lib_062111.fasta"
    header,seq="",[]
    def add():
        if header in seeds:
            seed=seeds[header];full="".join(seq)
            if len(full)%seed["length"]:raise ValueError("incomplete full-member parent")
            for start in range(0,len(full),seed["length"]):
                member=full[start:start+seed["length"]]
                if member in wanted:
                    refs[member][(seed["site"],)].append(dict(parent=header,member_ordinal=start//seed["length"]+1,**seed))
    for line in fasta.open():
        if line.startswith(">"):
            add();header,seq=line.strip()[1:],[]
        else:seq.append(line.strip())
    add()
    sample_path=ROOT/f"data/{ds}/metadata/sdrf.tsv"
    samples={r["comment[data file]"]:r for r in read_tsv(sample_path)}
    common=ROOT/f"results/{ds}/benchmark_inputs/msfragger_primary/common/psm_manifest.tsv"
    confidence={r["spectrum_id"]:r for r in read_tsv(common)}
    normalized=ROOT/f"results/{ds}/formal/unified_search/normalized/msfragger_target_psm.tsv"
    for r in read_tsv(normalized):
        if r["spectrum_id"] in confidence:
            c=confidence[r["spectrum_id"]]
            if c["peptide_sequence"]==r["peptide_sequence"] and str(c["charge"])==str(r["charge"]):
                c["identification_qvalue"]=r["psm_q_value"]
                c["identification_qvalue_source"]=str(normalized)
    return refs,samples,confidence,[str(seed_path),str(fasta),str(sample_path),str(common)]


def barber_design():
    ds="PXD008707"
    path=ROOT/f"data/{ds}/ground_truth/original_supplementary/41587_2018_BFnbt4150_MOESM55_ESM.xlsx"
    w=Workbook(path);it=w.rows("FINAL FILE");next(it);_,head=next(it);design={}
    for rn,values in it:
        r=dict(zip(head,values))
        # Preserve original lower-case phosphoserine design encoding.
        pid=str(r.get("ID", ""))
        text=r.get("Phosphosite amino acid sequence (s = pSer)")
        if text:
            seq,sites,_=notation(text,"encoded");design[pid]=(seq,sites,rn)
    w.close()
    wanted={p["peptide_sequence"] for p in read_tsv(freeze_for(ds))}
    prefix=defaultdict(list)
    for seq in wanted:prefix[seq[:7]].append(seq)
    refs=defaultdict(lambda:defaultdict(list));header="";chunks=[]
    fasta=ROOT/f"data/{ds}/ground_truth/original_supplementary/phosphodisplay_searchdatabase.fasta"
    def add():
        m=re.match(r"sp\|OLS(\d+)\|",header)
        if not m or m[1] not in design:return
        full="".join(chunks);dseq,sites,row=design[m[1]]
        offsets=[m.start() for m in re.finditer("(?="+re.escape(dseq)+")",full)]
        source_sites=sorted({s+offset for s in sites for offset in offsets})
        for start in range(len(full)):
            for seq in prefix.get(full[start:start+7],[]):
                if full.startswith(seq,start):
                    actual=tuple(s-start for s in source_sites if start<s<=start+len(seq))
                    if len(actual)==1:refs[seq][actual].append(dict(parent_id=m[1],design_source_row=row,design_sequence=dseq,parent_sequence=full,product_start=start+1))
    for line in fasta.open():
        if line.startswith(">"):
            add();header,chunks=line.strip()[1:],[]
        else:chunks.append(line.strip())
    add()
    summary=ROOT/f"data/{ds}/ground_truth/literature_round2/originals/phosphodisplay_txt_members/summary.txt"
    samples={r["Raw file"]+".raw":r for r in read_tsv(summary)}
    return refs,samples,[str(path),str(fasta),str(summary)]


def main():
    original = read_tsv(OLD / "stage01/truth_mapping_audit.tsv")
    old_by = {r["psm_id"]:r for r in original}
    spectra = {r["psm_id"]:r for r in read_tsv(OLD / "shared_spectra/spectrum_metadata.tsv")}
    refs31171, runs31171, sources31171 = ispi_design()
    refs759,samples759,confidence759,sources759=direct_library_design()
    refs8707,samples8707,sources8707=barber_design()
    plate_source = ROOT / "data/PXD004573/ground_truth/original_supplementary/41587_2017_BFnbt3908_MOESM3_ESM.txt"
    plate = defaultdict(lambda:defaultdict(list))
    for rn,line in enumerate(plate_source.read_text().splitlines(),1):
        if line.strip():
            seq,sites,mods=notation(line,"unimod")
            if len(sites)==1:
                plate[seq][tuple(sites)].append(dict(row=rn,notation=line,modifications=mods))
    seven_source = ROOT / "data/PXD028601/ground_truth/original_supplementary/Figure_2b.txt"
    seven = defaultdict(lambda:defaultdict(list))
    for rn,r in enumerate(read_tsv(seven_source),2):
        seq,sites,_=notation(r["Modified peptide"],"ph")
        seven[seq][tuple(sites)].append(dict(row=rn,notation=r["Modified peptide"]))
    sys.path.insert(0,str(CODE / "pipelines/prepare_data/synthetic_dda"))
    from pipelines.prepare_data.synthetic_dda.build_pxd014525_manufacturer_design import parse_spt_kit54, parse_spt_kit52_tyr
    vendor_path = ROOT / "data/PXD014525/ground_truth/literature_round2/originals/SPT-Set-Non-quantified-PTM-Peptide-List-V04.xlsx"
    vendor = defaultdict(lambda:defaultdict(list))
    for r in parse_spt_kit54(vendor_path)+parse_spt_kit52_tyr(vendor_path):
        if int(r["phosphate_count"])==1:
            vendor[r["peptide_sequence"]][positions(r["phospho_sites"])].append(r)
    # Retain every compatible independent parent of an identified tryptic
    # product. A reference peptide is not required to equal its cleavage product.
    # Boundaries must be explicit tryptic cuts; arbitrary substring joins are not
    # admitted. Parent alternatives, including conflicting isomers, are retained.
    for ds, design_map in [("PXD028601",seven),("PXD004573",plate),("PXD014525",vendor)]:
        wanted={p["peptide_sequence"] for p in read_tsv(freeze_for(ds)) if p["peptide_sequence"] not in design_map}
        parents=list(design_map.items())
        for seq in wanted:
            for parent, forms in parents:
                for m in re.finditer("(?="+re.escape(seq)+")",parent):
                    start,end=m.start(),m.start()+len(seq)
                    nterm=start==0 or (parent[start-1] in "KR" and parent[start]!="P")
                    cterm=end==len(parent) or (parent[end-1] in "KR" and parent[end]!="P")
                    if not (nterm and cterm):
                        continue
                    for parent_sites,evidence in forms.items():
                        retained=tuple(s-start for s in parent_sites if start<s<=end)
                        if len(retained)==1:
                            design_map[seq][retained].append(dict(parent_sequence=parent,parent_sites=parent_sites,
                                product_start_1based=start+1,product_end_1based=end,independent_parent_evidence=evidence,
                                mapping="explicit tryptic product; all independent parents retained; no predicted sites used"))
    allrows, summary = [], []
    for ds in DATASETS:
        frozen = read_tsv(freeze_for(ds))
        recovered_file = OUT / ds / "truth_recovered.tsv"
        recovered = {r["psm_id"]:r for r in read_tsv(recovered_file)} if recovered_file.exists() else {}
        # Latest full independent original-observation chain for 8707; includes
        # all design parents, rather than the search-selected protein only.
        barber = defaultdict(list)
        if ds == "PXD008707":
            wanted = {(r["raw_file"],r["native_scan"],r["charge"],r["peptide_sequence"]) for r in frozen}
            import csv
            with (MAP / "resolution_round5/PXD008707_unbiased_psm_cohort.tsv").open() as f:
                for r in csv.DictReader(f,delimiter="\t"):
                    key=(r["raw_file"],r["scan_number"],r["charge"],r["peptide_sequence"])
                    if key in wanted:
                        barber[key].append(r)
        rows=[]
        for p in frozen:
            old=old_by[p["psm_id"]]
            r=dict(recovered.get(p["psm_id"],old))
            options = {positions(s) for s in r.get("independent_true_site_alternatives",r.get("true_phospho_sites","")).split("|") if s}
            if not options and r.get("true_phospho_sites"):
                options={positions(r["true_phospho_sites"])}
            source, provenance, level = r.get("source_path",""),r.get("source_provenance",""),"T1"
            reason=""
            if ds=="PXD031171":
                pool,run_row=runs31171[p["raw_file"]]
                mapping=refs31171[(pool,p["peptide_sequence"])]
                options=set(mapping)
                source="|".join(sources31171)
                provenance=json.dumps(dict(subpool=pool,run_table_row=run_row,all_matching_independent_designs={str(k):v for k,v in mapping.items()}),separators=(",",":"))
                level="T2"
                reason="independent subpool and full encoded-design/author-tryptic-coordinate agreement; mass-field disagreement moved to spectrum identity"
            elif ds=="PXD004573":
                options=set(plate[p["peptide_sequence"]]);source=str(plate_source)
                provenance=json.dumps({str(k):v for k,v in plate[p["peptide_sequence"]].items()},separators=(",",":"));level="T3"
                reason="complete mixed synthetic sample design at fixed sequence/phosphate count; no per-scan truth label required"
            elif ds=="PXD028601":
                options=set(seven[p["peptide_sequence"]]);source=str(seven_source)
                provenance=json.dumps({str(k):v for k,v in seven[p["peptide_sequence"]].items()},separators=(",",":"));level="T3"
                reason="independent seven-standard sample has one design form per identified sequence/phosphate count"
            elif ds=="PXD014525":
                options=set(vendor[p["peptide_sequence"]]);source=str(vendor_path)
                provenance=json.dumps({str(k):v for k,v in vendor[p["peptide_sequence"]].items()},separators=(",",":"));level="T3"
                reason="original manufacturer design reparsed; absent monophosphate design and isomers remain unresolved"
            elif ds=="PXD008707":
                key=(p["raw_file"],p["native_scan"],p["charge"],p["peptide_sequence"])
                matches=barber.get(key,[])
                mapping=refs8707[p["peptide_sequence"]]
                options=set(mapping) if samples8707.get(p["raw_file"],{}).get("Experiment","").startswith("Sep ") else set()
                source="|".join(sources8707)
                provenance=json.dumps(dict(sample=samples8707.get(p["raw_file"],{}),
                    all_independent_design_parents={str(k):v for k,v in mapping.items()},
                    exact_original_observations=[dict(source_file=m["source_file"],source_row=m["source_row"],source_PEP=m["source_PEP"]) for m in matches]),separators=(",",":"));level="T3"
                reason="complete original encoded design+FASTA+synthetic Sep sample; all compatible parent sites retained; per-scan charge/chemistry is a separate axis"
            elif ds=="PXD013210":
                level="T2";reason="original publisher pool answer and matching sequence/phosphate count; spectrum integrity and chemistry are separate axes"
            elif ds=="PXD000759":
                mapping=refs759[p["peptide_sequence"]]
                lib_match=re.fullmatch(r"lib(\d+)_direct\.raw",p["raw_file"])
                expected_lib=int(lib_match[1]) if lib_match else None
                pool_mapping={s:[m for m in parents if m["lib"]==expected_lib] for s,parents in mapping.items()}
                pool_mapping={s:parents for s,parents in pool_mapping.items() if parents}
                c=confidence759.get(p["spectrum_id"],{})
                try:good_q=0<=float(c.get("identification_qvalue",""))<.01
                except (ValueError,TypeError):good_q=False
                synthetic=samples759.get(p["raw_file"],{}).get("factor value[synthetic peptide]","").lower().startswith("synthetic")
                if good_q and synthetic and p["raw_file"].endswith("_direct.raw"):
                    options=set(pool_mapping)
                else:options=set()
                source="|".join(sources759)
                provenance=json.dumps(dict(independent_full_members={str(k):v for k,v in mapping.items()},
                    sample_library=expected_lib,compatible_sample_members={str(k):v for k,v in pool_mapping.items()},
                    original_synthetic_sample=samples759.get(p["raw_file"],{}),identification=c),separators=(",",":"))
                level="T3";reason="unique full synthetic design form in original direct sample + real benchmark q<0.01 identification; extra author per-scan PIN not required as truth"
            elif ds=="PXD007058":
                level="T2";reason="original synthesis pool answers and exact run membership reused after original-cell verification"
            elif ds=="PXD006722":
                # Do not reinterpret background/light PSMs as heavy synthetic probes.
                options=set();level="";reason="historical search omitted heavy labels and HEK background; independent heavy/light re-identification in progress"
            if not options:
                status="UNRESOLVED"
            elif len(options)>1:
                status="AMBIGUOUS"
            elif any(len(s)!=1 or not set(s)<=set(positions(p["candidate_sites"])) for s in options):
                status="UNRESOLVED"
                reason+="; design site outside frozen localization problem"
            else:
                status="VERIFIED"
            spec=spectra[p["psm_id"]]
            spectrum_status=spec["physical_spectrum_status"]
            if ds=="PXD031171" and r.get("truth_status")=="VERIFIED":
                spectrum_status="PASS_NATIVE_RECORDED_PRECURSOR"
            chemistry_status="UNRESOLVED_FIXED_C" if "C" in p["peptide_sequence"] else "PASS_CURRENT_CONTRACT"
            if ds in {"PXD006722","PXD004573"}:
                chemistry_status="HEAVY_LABEL_CONTRACT_REQUIRES_REPAIR"
            if ds=="PXD013210":
                spectrum_status="SOURCE_REDOWNLOADED_VERIFIED_HISTORICAL_CONVERSION_REQUIRES_COMPARE"
                if "NONPHOSPHO_CHEMISTRY_MISMATCH" in r.get("all_reasons",""):
                    chemistry_status="NONPHOSPHO_MODIFICATION_CONFLICT"
            rows.append(dict(dataset=ds,psm_id=p["psm_id"],raw_file=p["raw_file"],native_scan=p["native_scan"],charge=p["charge"],
                peptide_sequence=p["peptide_sequence"],n_phospho=1,original_truth_status=old["truth_status"],truth_validity=status,
                truth_status=status,true_phospho_sites=";".join(map(str,next(iter(options)))) if len(options)==1 else "",
                independent_true_site_alternatives="|".join(";".join(map(str,s)) for s in sorted(options)),
                truth_evidence_level=level if options else "",truth_reassessment_reason=reason,
                truth_source=source,source_path=source,source_provenance=provenance,
                spectrum_identity=spectrum_status,spectrum_identity_details=r.get("all_reasons",old["all_reasons"]),
                identification_quality="SOURCE_CONFIDENCE_TO_BE_RECONCILED",chemical_consistency=chemistry_status,
                method_eligibility="PER_METHOD_SEPARATE_TABLE",all_reasons="" if status=="VERIFIED" else "INDEPENDENT_ISOMERS" if status=="AMBIGUOUS" else "NO_UNIQUE_INDEPENDENT_DESIGN_FORM",
                historical_freeze_modified=False))
        save(OUT / ds / "truth_dimensions_v2.tsv",rows)
        before=sum(old_by[r["psm_id"]]["truth_status"]=="VERIFIED" for r in rows)
        after=sum(r["truth_status"]=="VERIFIED" for r in rows)
        summary.append(dict(dataset=ds,original_verified_truth_count=before,reassessed_verified_truth_count=after,
            recovered_truth_count=sum(r["truth_status"]=="VERIFIED" and r["original_truth_status"]!="VERIFIED" for r in rows),
            remaining_ambiguous_count=sum(r["truth_status"]=="AMBIGUOUS" for r in rows),remaining_unresolved_count=sum(r["truth_status"]=="UNRESOLVED" for r in rows),
            truth_evidence_levels=json.dumps(dict(Counter(r["truth_evidence_level"] for r in rows if r["truth_status"]=="VERIFIED"))),
            recovery_reason=rows[0]["truth_reassessment_reason"],frozen_psms=len(frozen)))
        allrows.extend(rows)
        print(ds,before,"->",after,flush=True)
    save(OUT / "truth_mapping_audit.tsv",allrows)
    save(OUT / "truth_recovery_before_after.csv",summary)
    save(OUT / "remaining_truth_blockers.tsv",[r for r in allrows if r["truth_status"]!="VERIFIED"])
    js(OUT / "truth_policy_v2.json",dict(policy="T1/T2/T3 independent truth; five dimensions separated",truth_admission_uses_tool_prediction=False,
        physics_or_chemistry_or_method_support_does_not_invalidate_design=True,unresolved_mixed_positional_isomers_remain_ambiguous=True,
        counts=summary,historical_freeze_modified=False))


if __name__=="__main__":
    main()
