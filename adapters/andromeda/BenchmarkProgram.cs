using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Ms;
using Ms.Annot;
using Ms.Fragment;
using Ms.Mol;

// Called only by the isolated source copy. Each worker is a separate process.
public static class AndromedaAdapterHooks {
    public static Action<Peptide> Prepare = p => {};
    public static Action<PeptideModificationState, double> Candidate = (p, s) => {};
}
public class BenchmarkPsm {
    public string Id { get; set; }
    public string Sequence { get; set; }
    public int Charge { get; set; }
    public int PhosphoCount { get; set; }
    public int[] OxidationSites { get; set; } = Array.Empty<int>();
    public FixedInputModification[] FixedInputModifications { get; set; } = Array.Empty<FixedInputModification>();
    public double[] Mz { get; set; }
    public float[] Intensity { get; set; }
}
public class FixedInputModification {
    public int Position { get; set; }
    public string Name { get; set; }
}
public class Settings {
    public double Tolerance { get; set; } = 20;
    public string ToleranceUnit { get; set; } = "ppm";
    public int Topx { get; set; } = 10;
    public bool HigherCharges { get; set; } = true;
    public bool IncludeWater { get; set; } = true;
    public bool IncludeAmmonia { get; set; } = true;
}
public class CandidateScore {
    public int[] Sites { get; set; }
    public double Score { get; set; }
}
public static class Program {
    static readonly JsonSerializerOptions JsonOptions = new JsonSerializerOptions();
    static int[] Sites(PeptideModificationState state, int length, ushort index) {
        return Enumerable.Range(0, length).Where(i => state.GetModificationAt(i) == index).Select(i => i + 1).ToArray();
    }
    static void ApplyOxidation(Peptide peptide, int[] positions, Modification oxidation) {
        foreach (int pos in positions) peptide.FixedModifications.SetModificationAt(pos - 1, oxidation.Index);
    }
    static double ApplyInputModifications(Peptide peptide, FixedInputModification[] mods) {
        double mass = 0;
        var seen = new HashSet<int>();
        var definitions = new Dictionary<string, Tuple<char,string>> {
            {"Carbamidomethyl", Tuple.Create('C', "Carbamidomethyl (C)")},
            {"Label:13C(6)15N(2)", Tuple.Create('K', "Lys8")},
            {"Label:13C(6)15N(4)", Tuple.Create('R', "Arg10")}
        };
        foreach (var m in mods) {
            if (!definitions.ContainsKey(m.Name)) throw new ArgumentException("Unsupported fixed input modification: " + m.Name);
            var d = definitions[m.Name];
            if (m.Position < 1 || m.Position > peptide.Sequence.Length || peptide.Sequence[m.Position-1] != d.Item1 || !seen.Add(m.Position))
                throw new ArgumentException("Invalid or duplicate fixed input modification position");
            var mod = Tables.Modifications[d.Item2];
            peptide.FixedModifications.SetModificationAt(m.Position-1, mod.Index);
            mass += mod.DeltaMass;
        }
        return mass;
    }
    static void SelfTest() {
        // Two M residues, only the first oxidized: exact prefix shifts must be +O
        // throughout, rather than +2O in the suffix containing the second M.
        var oxidation = Tables.Modifications["Oxidation (M)"];
        var baseline = new Peptide("MAMSTK");
        var modified = new Peptide("MAMSTK");
        ApplyOxidation(modified, new[] { 1 }, oxidation);
        var none = new PeptideModificationState(baseline.Sequence.Length);
        var a = Pscore.GetNtermMasses(baseline.Sequence, baseline.FixedModifications, none);
        var b = Pscore.GetNtermMasses(modified.Sequence, modified.FixedModifications, none);
        for (int i = 0; i < a.Length; i++)
            if (Math.Abs((b[i] - a[i]) - oxidation.DeltaMass) > 1e-8) throw new Exception("Fixed oxidation prefix mass verification failed");
        Console.WriteLine("PASS: fixed-position oxidation mass shifts; second M remains unmodified");
        var heavy = new Peptide("STCKR");
        var light = new Peptide("STCKR");
        var mods = new[] { new FixedInputModification {Position=3,Name="Carbamidomethyl"},
            new FixedInputModification {Position=4,Name="Label:13C(6)15N(2)"},
            new FixedInputModification {Position=5,Name="Label:13C(6)15N(4)"} };
        var extra = ApplyInputModifications(heavy, mods);
        var n = new PeptideModificationState(5);
        var hm = Pscore.GetNtermMasses(heavy.Sequence,heavy.FixedModifications,n);
        var lm = Pscore.GetNtermMasses(light.Sequence,light.FixedModifications,n);
        for (int i=0;i<hm.Length;i++) {
            double shift = mods.Where(m=>m.Position<=i+1).Sum(m=>Tables.Modifications[
                m.Name=="Carbamidomethyl"?"Carbamidomethyl (C)":m.Name=="Label:13C(6)15N(2)"?"Lys8":"Arg10"].DeltaMass);
            if (Math.Abs(hm[i]-lm[i]-shift)>1e-8) throw new Exception("Fixed heavy/C fragment mass verification failed");
        }
        Console.WriteLine("PASS: fixed-position heavy K/R and C masses; no relocation of non-phospho mods");
    }
    public static int Main(string[] args) {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        GlobalConstants.winformsApplication = false;
        if (args.Length == 1 && args[0] == "--self-test") { SelfTest(); return 0; }
        if (args.Length != 3) { Console.Error.WriteLine("Usage: Localize input.jsonl output.jsonl config.json"); return 2; }
        var settings = JsonSerializer.Deserialize<Settings>(File.ReadAllText(args[2]));
        if (settings.Tolerance <= 0 || (settings.ToleranceUnit != "ppm" && settings.ToleranceUnit != "Da") || settings.Topx < 2 || settings.Topx > 50)
            throw new ArgumentException("Invalid localization settings");
        var phospho = Tables.Modifications["Phospho (STY)"];
        var oxidation = Tables.Modifications["Oxidation (M)"];
        using (var writer = new StreamWriter(args[1])) {
            int processed = 0;
            foreach (string line in File.ReadLines(args[0])) {
                var row = JsonSerializer.Deserialize<BenchmarkPsm>(line);
                object result;
                try {
                    if (string.IsNullOrWhiteSpace(row.Id) || !AminoAcid.ValidSequence(row.Sequence) || row.Mz == null || row.Intensity == null || row.Mz.Length == 0 || row.Mz.Length != row.Intensity.Length || row.Charge < 1)
                        throw new ArgumentException("Invalid sequence, charge or peaks");
                    if (row.Mz.Any(x => !double.IsFinite(x) || x <= 0) || row.Intensity.Any(x => !float.IsFinite(x) || x < 0))
                        throw new ArgumentException("Invalid peak value");
                    if (row.PhosphoCount != 1) throw new ArgumentException("Frozen benchmark adapter requires single phosphorylation");
                    if (row.Sequence.Count(c => "STY".Contains(c)) < 2) throw new ArgumentException("Fewer than two localization candidates");
                    if (row.OxidationSites.Distinct().Count() != row.OxidationSites.Length || row.OxidationSites.Any(p => p < 1 || p > row.Sequence.Length || row.Sequence[p-1] != 'M'))
                        throw new ArgumentException("Invalid fixed oxidation positions");
                    for (int i = 1; i < row.Mz.Length; i++) if (row.Mz[i] < row.Mz[i-1]) throw new ArgumentException("Unsorted peaks");
                    var candidates = new List<CandidateScore>();
                    AndromedaAdapterHooks.Prepare = p => { ApplyOxidation(p, row.OxidationSites, oxidation); ApplyInputModifications(p,row.FixedInputModifications); };
                    AndromedaAdapterHooks.Candidate = (p, scoreValue) => candidates.Add(new CandidateScore { Sites = Sites(p, row.Sequence.Length, phospho.Index), Score = scoreValue });
                    var peptide = new Peptide(row.Sequence);
                    double mass = peptide.MonoIsotopicMass + phospho.DeltaMass + row.OxidationSites.Length * oxidation.DeltaMass;
                    mass += ApplyInputModifications(peptide,row.FixedInputModifications);
                    int missed = 0;
                    for (int i = 0; i < row.Sequence.Length - 1; i++) if ((row.Sequence[i] == 'K' || row.Sequence[i] == 'R') && row.Sequence[i+1] != 'P') missed++;
                    bool incomplete; PeptideModificationState best; int count; float delta;
                    PeakAnnotation[] annotations; float[] intensities, diffs; double[] masses;
                    Dictionary<ushort, float[]> probabilities, scoreDiffs; int nloss;
                    double score = Pscore.CalcPtmScore(settings.Tolerance, settings.ToleranceUnit, settings.Topx,
                        row.Sequence, Array.Empty<Modification>(), new[] { phospho }, new[] { row.PhosphoCount },
                        row.Mz, row.Intensity, null, null, null, null, row.Charge, out incomplete, out best,
                        out count, out delta, out annotations, out intensities, out diffs, out masses,
                        out probabilities, out scoreDiffs, FragmentationType.hcd, settings.HigherCharges,
                        settings.IncludeWater, settings.IncludeAmmonia, null, false, mass, missed, false, out nloss);
                    var probs = probabilities[phospho.Index];
                    if (!double.IsFinite(score) || !float.IsFinite(delta) || probs.Any(x => !float.IsFinite(x)) || candidates.Any(c => !double.IsFinite(c.Score)))
                        throw new Exception("Non-finite score/probability");
                    if (candidates.Count != count) throw new Exception("Candidate observer count mismatch");
                    result = new { row.Id, Status = "ok", Score = score, Delta = delta,
                        BestSites = Sites(best, row.Sequence.Length, phospho.Index), SiteProbabilities = probs,
                        CandidateCount = count, Incomplete = incomplete, MatchedPeaks = annotations.Length,
                        NeutralLossMode = nloss, NeutralPeptideMass = mass, Candidates = candidates };
                } catch (Exception ex) {
                    result = new { row.Id, Status = "error", Error = ex.ToString() };
                }
                writer.WriteLine(JsonSerializer.Serialize(result, JsonOptions));
                if (++processed % 1000 == 0) { writer.Flush(); Console.Error.WriteLine("processed=" + processed); }
            }
        }
        return 0;
    }
}
