"""Remove local paths and optional TESS image caches from a staged build only."""
import json
from pathlib import Path, PureWindowsPath
import sys


def prepare(exe):
    dist=Path(exe).resolve(strict=True)
    if dist.name!='ASTROVET.exe' or dist.parent.name!='ASTROVET':
        raise ValueError('Expected the staged ASTROVET executable')
    folder=dist.parent/'_internal/astrovet_assets'
    report=folder/'artifacts/reports/training_evaluation_report.json'
    if report.resolve().is_relative_to(dist.parent) is False or report.stat().st_nlink>1:
        raise ValueError('Expected a private staging copy')
    def clean(v):
        if isinstance(v,dict):
            return {k:clean(value) for k,value in v.items()}
        if isinstance(v,list):
            return [clean(item) for item in v]
        if isinstance(v,str) and PureWindowsPath(v).is_absolute():
            return PureWindowsPath(v).name
        return v
    report.write_text(json.dumps(clean(json.loads(report.read_text())),indent=2),encoding='utf8')
    images=folder/'data/pixel_cutouts'
    for f in images.glob('*'):
        if f.resolve().is_relative_to(dist.parent) and f.is_file() and f.suffix in ('.fits','.zip'):
            f.unlink()


if __name__=='__main__':
    prepare(sys.argv[1])
