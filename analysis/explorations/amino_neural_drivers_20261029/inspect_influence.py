"""Inspect existing prediction contributions; performs no model fitting."""
from pathlib import Path
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent


def main():
    predictions=pd.read_csv(OUT/'predictions.csv')
    part=predictions.loc[predictions.target.eq('amino_relative')&predictions.model.isin(['full','transfer'])].copy()
    part['baseline_se']=(part.observed-part.baseline)**2
    part['model_se']=(part.observed-part.predicted)**2
    part['error_improvement']=part.baseline_se-part.model_se
    genus_rows,strain_rows=[],[]
    for model,data in part.groupby('model'):
        baseline=data.baseline_se.sum()
        error=data.model_se.sum()
        improvement=baseline-error
        for genus,group in data.groupby('genus'):
            genus_rows.append(dict(model=model,genus=genus,n=len(group),
                baseline_sse=group.baseline_se.sum(),model_sse=group.model_se.sum(),
                error_improvement=group.error_improvement.sum(),
                share_of_net_improvement=group.error_improvement.sum()/improvement,
                gain_without_genus=1-(error-group.model_se.sum())/(baseline-group.baseline_se.sum())))
        for row in data.itertuples():
            strain_rows.append(dict(model=model,strain=row.strain,genus=row.genus,source_group=row.source_group,
                error_improvement=row.error_improvement,share_of_net_improvement=row.error_improvement/improvement,
                gain_without_strain=1-(error-row.model_se)/(baseline-row.baseline_se)))
    pd.DataFrame(genus_rows).to_csv(OUT/'genus_influence.csv',index=False)
    pd.DataFrame(strain_rows).to_csv(OUT/'strain_influence.csv',index=False)
    neural=pd.read_csv(OUT/'neural_contributions.csv')
    full=part.loc[part.model.eq('full')]
    baseline=full.baseline_se.sum()
    full_gain=1-full.model_se.sum()/baseline
    frozen=[]
    for neuron,data in neural.groupby('neuron'):
        drop_error=np.sum((data.observed_delta-data.predicted_delta+data.contribution)**2)
        drop_gain=1-drop_error/baseline
        frozen.append(dict(neuron=neuron,full_gain=full_gain,frozen_removal_gain=drop_gain,
                           frozen_removal_damage=full_gain-drop_gain))
    pd.DataFrame(frozen).to_csv(OUT/'fixed_model_neuron_removal.csv',index=False)
    print('GENUS INFLUENCE')
    print(pd.DataFrame(genus_rows).round(4).to_string(index=False))
    print('LARGEST STRAIN INFLUENCES')
    print(pd.DataFrame(strain_rows).sort_values('error_improvement',ascending=False).head(12).round(4).to_string(index=False))
    print('FROZEN REMOVAL')
    print(pd.DataFrame(frozen).sort_values('frozen_removal_damage',ascending=False).round(4).to_string(index=False))


if __name__=='__main__':
    main()
