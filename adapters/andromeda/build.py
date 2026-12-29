"""Build an isolated legacy source copy; never modify the supplied source."""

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
import json
import os
import shutil
import subprocess

ROOT = DATA


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build(output, dotnet):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'tools/Andromeda/code_andromeda'
    if not (source / 'Ms').is_dir() or not (source / 'Utils').is_dir():
        raise FileNotFoundError(
            f'Andromeda source is required at {source} with Ms/ and Utils/'
        )
    runtime = output / 'runtime'
    runtime.mkdir()
    shutil.copytree(source / 'Ms', runtime / 'source/Ms')
    shutil.copytree(source / 'Utils', runtime / 'source/Utils')
    templates = CODE / 'adapters/andromeda'
    for name in ['Localize.csproj', 'Headless.cs', 'Program.cs']:
        shutil.copy2(templates / name, runtime / name)
    changes = []
    for path in (runtime / 'source').rglob('*.cs'):
        try:
            value = path.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            value = path.read_text(encoding='cp1252')
            path.write_text(value)
            changes.append({'file': str(path.relative_to(runtime)), 'change': 'cp1252 to UTF-8'})
        original = value
        if path.name == 'FileUtil.cs':
            old = 'string p = Application.ExecutablePath;\n\t\t\tp = p.Substring(0, p.LastIndexOf("\\\\")) + "\\\\conf\\\\";\n\t\t\treturn p;'
            if value.count(old) != 1:
                raise ValueError('Legacy configuration path anchor changed')
            value = value.replace(old, 'return System.IO.Path.Combine(System.AppContext.BaseDirectory, "conf") + System.IO.Path.DirectorySeparatorChar;')
        if path.name == 'Pscore.cs':
            start = value.index('//positioning')
            end = value.index('public static double Score(', start)
            region = value[start:end]
            # Fixed-position non-phospho modifications only; do not enumerate them.
            anchor = 'p.ApplyFixedModifications(fixedMods);'
            assert region.count(anchor) == 1
            region = region.replace(anchor, anchor + '\n            AndromedaAdapterHooks.Prepare(p);')
            anchor = 'ushort[] mm = mpep.Modifications;'
            assert region.count(anchor) == 1
            region = region.replace(anchor, 'AndromedaAdapterHooks.Candidate(mpep, score);\n                ' + anchor)
            value = value[:start] + region + value[end:]
        if value != original:
            path.write_text(value)
            changes.append({'file': str(path.relative_to(runtime)), 'change': 'path portability' if path.name == 'FileUtil.cs' else 'two adapter hooks: fixed-position modifications and candidate score observation'})
    manifest = {
        'source_root': str(source),
        'original_sha256': {str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob('*')) if p.is_file()},
        'adapter_sha256': {str(p.relative_to(CODE)): sha256(p) for p in [Path(__file__), templates / 'BenchmarkProgram.cs', templates / 'Program.cs', templates / 'Localize.csproj', templates / 'Headless.cs']},
        'changes': changes,
        'excluded': ['Ms/Mol/Copy of ProteinSet.cs', 'Ms/Util/SortedDictionaryTies.cs', 'Ms/XMLSerialization.cs', 'AndromedaCmd/Program.cs'],
        'scoring_formula_changed': False,
        'xml_compatibility': 'Headless.cs implements the used XmlSerializer-based DeserializeObject; unused workflow APIs excluded',
    }
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
    (runtime / 'NuGet.Config').write_text('<configuration><packageSources><clear /></packageSources></configuration>')
    env = dict(os.environ, DOTNET_CLI_HOME=str(output / 'dotnet-home'), DOTNET_SKIP_FIRST_TIME_EXPERIENCE='1', DOTNET_CLI_TELEMETRY_OPTOUT='1')
    with (output / 'build.log').open('w') as log:
        subprocess.run([dotnet, 'build', str(runtime / 'Localize.csproj'), '-c', 'Release', '-o', str(output / 'bin'), '--nologo'], stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    subprocess.run([dotnet, str(output / 'bin/Localize.dll'), '--self-test'], check=True, env=env)
    return output / 'bin/Localize.dll'


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dotnet', default=shutil.which('dotnet') or os.environ.get("DOTNET_BIN", "dotnet"))
    args = parser.parse_args()
    print(build(args.output_dir, args.dotnet))
