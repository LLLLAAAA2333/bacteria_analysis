"""Compact report tables, numeric checks and final artifact hashes."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    directory=OUT/'report_tables'
    directory.mkdir(exist_ok=True)
    report=(OUT/'REPORT.md').read_text()
    associations=pd.read_csv(OUT/'associations.csv')
    within=associations.loc[associations.scope.eq('within_genus')&associations.coordinate.eq('relative')]
    table=within.pivot(index='scope_label',columns='relation',values='r')
    table=table.join(pd.read_csv(OUT/'genus_support.csv').set_index('genus'))
    table.index.name='genus'
    table.to_csv(directory/'genus_directions.csv')
    for value in table[['ADF_M','ADF_C','ADF_M_given_C','ADF_C_given_M']].to_numpy().ravel():
        if np.isfinite(value):
            assert f'{value:+.3f}'.replace('-','−') in report,value
    directions=dict(marginal_expected_pair=int((table.ADF_M.gt(0)&table.ADF_C.lt(0)).sum()),
        marginal_n=len(table),conditional_expected_pair=int((table.ADF_M_given_C.gt(0)&table.ADF_C_given_M.lt(0)).sum()),
        conditional_n=int(table[['ADF_M_given_C','ADF_C_given_M']].notna().all(axis=1).sum()))
    assert directions==dict(marginal_expected_pair=7,marginal_n=9,conditional_expected_pair=4,conditional_n=8)
    performance=pd.read_csv(OUT/'performance.csv')
    primary=performance.loc[performance.weighting.eq('strain_equal')]
    cond=primary.loc[primary.task.eq('conditional_decoding')].copy()
    enc=primary.loc[primary.task.eq('encoding')].copy()
    for frame,name in [(cond,'conditional_information'),(enc,'adf_encoding')]:
        frame['gain_percent']=frame.gain*100
        frame.to_csv(directory/f'{name}.csv',index=False)
    for value in cond.gain:
        assert f'{value*100:.2f}%' in report,value
    for value in enc.loc[enc.coordinate.eq('relative'),'gain']:
        assert f'{value*100:.2f}%' in report,value
    for match in re.finditer(r'\]\((/[^)]+)\)',report):
        assert Path(match.group(1)).exists(),match.group(1)
    manifest=json.loads((OUT/'manifest.json').read_text())
    for path,h in {**manifest['input_hashes'],**manifest['code_hashes']}.items():
        assert digest(ROOT/path)==h,path
    audit=json.loads((OUT/'verification.json').read_text())
    assert audit['n_verified_states']==90 and audit['n_inner_target_checks']==360
    images=[p for folder in ['figures','supporting_figures'] for p in sorted((OUT/folder).glob('*.png'))]
    assert len(images)==4
    for path in images:
        for suffix in ['.png','.svg','.pdf']:
            assert path.with_suffix(suffix).stat().st_size>1000
    files=[path for path in OUT.rglob('*') if path.is_file()
        and '__pycache__' not in path.parts
        and path.name not in ['.DS_Store','delivery_manifest.json','delivery.log']]
    result=dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        direction_summary=directions,conditional_gains=cond[['coordinate','target','gain_percent']].to_dict('records'),
        encoding_gains=enc[['coordinate','model','gain_percent']].to_dict('records'),
        verification=audit,report_numeric_checks_passed=True,all_report_links_exist=True,
        figures=[str(p.relative_to(OUT)) for p in images],figure_formats=['PNG','PDF','SVG'],
        hash_exclusions=['delivery_manifest.json','delivery.log','__pycache__','.DS_Store'],
        file_hashes={str(p.relative_to(OUT)):digest(p) for p in sorted(files)})
    (OUT/'delivery_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(directions,indent=2))
    print(f'Checked report numbers, protected inputs and {len(files)} saved artifacts.')


if __name__=='__main__':
    main()
