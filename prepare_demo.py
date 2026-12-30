"""Restore the app's original clips and weights locally. No training required."""
import csv
from pathlib import Path
from zipfile import ZipFile
from shutil import copyfile
from hashlib import file_digest
import json

ROOT = Path(__file__).resolve().parent
demo = ROOT / 'demo'
ref = ROOT / 'reference'

def main():
    files = json.loads((ROOT/'demo_assets.json').read_text())
    for path, expected in files.items():
        archive = ROOT/path
        if not archive.is_file():
            raise FileNotFoundError(f"Missing {path}. Download and extract the complete repository.")
        with archive.open('rb') as f:
            if file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError('Corrupt archive: '+path)
        with ZipFile(archive) as z:
            for member in z.infolist():
                target=demo/member.filename
                if not target.exists() or target.stat().st_size!=member.file_size:
                    z.extract(member,demo)
    copyfile(ROOT/'npc_labels.csv',demo/'npc_labels.csv')
    copyfile(ref/'benchmark.json',demo/'benchmark.json')
    for task in ('reply','audited','strict'):
        copyfile(ref/(task+'.json'),demo/'results'/task/'metrics.json')
    with (demo/'npc_labels.csv').open(encoding='utf8') as f:
        clips={r['clip'] for r in csv.DictReader(f)}
    assert len(clips)==100
    assert all((demo/'npc'/(k+ext)).is_file() for k in clips for ext in ('.mp4','.wav'))
    assert all((demo/'folds'/(k+'.pt')).is_file() for k in clips)
    assert len(list((demo/'footage').glob('*.mp4')))>=8
    print("Ready: 100 movement clips, paired audio, 8 dialogue clips and trained weights.")
if __name__=='__main__':
    main()
