# Raw amplitude versus unit-response PLS-SVD

全队列训练 Spearman ρ：raw 0.557；unit 重学双轴 0.621；固定原双轴后换 unit 0.473。四个普通留出块中，unit 重学版的 ρ 高于 raw 的为 0 个。逐块结果如下，不计算合并 OOF 相关。

u_i = a_i / ||a_i||_2 before centering; all 106 strains, 149 families and 13 coordinates retained.

| Scope | Block | n | Raw ρ / r | Unit refit ρ / r | Unit, fixed raw axes ρ / r |
|---|---:|---:|---:|---:|---:|
| full_cohort | 0 | 106 | 0.557 / 0.534 | 0.621 / 0.642 | 0.473 / 0.554 |
| held_out | 1 | 30 | -0.014 / -0.016 | -0.244 / -0.319 | -0.082 / -0.177 |
| held_out | 2 | 26 | 0.558 / 0.381 | 0.455 / 0.383 | 0.541 / 0.312 |
| held_out | 3 | 25 | 0.293 / 0.234 | 0.293 / 0.351 | 0.297 / 0.345 |
| held_out | 4 | 25 | 0.430 / 0.415 | 0.409 / 0.426 | 0.326 / 0.355 |

Raw results are reused, not refitted. Unit refit learns BOTH axes on training U. The frozen-axis control keeps old chemistry, w and v exactly; only the neural input, training unit mean and scalar calibration change. Full-cohort metrics are training descriptions.

All four animal-purged folds remain infeasible: training sizes 37/19/20/9 < 40. Ordinary folds retain shared animals/dates. No source-isolated generalization claim.

Unit y is dimensionless relative response configuration; raw y has ΔF/F0 units and retains strength. Correlation can be compared descriptively, while RMSE across these units cannot be compared directly. Projection gains also use each reading’s own target and baseline, not a common raw 13D endpoint.

## Neural weights

neuron,raw_amplitude,unit_refit
ASK,-0.0981372522465585,-0.183040880613397
ADL,0.0086680318152304,0.0127897542829254
ASI,-0.0345285867687765,-0.0471641006371418
AWA,0.0694513159923038,0.181776306256272
AWB,0.1123766018015547,0.1868108749786212
ASG,0.0068602036866744,0.0147520049536359
ADF,0.3611098800119875,0.598630669495506
ASH,0.2876292241619414,0.4097883056495783
ASJ,-0.083334582582933,-0.0772350635190671
ASEL,-0.0368900527704969,-0.0585530275300393
ASER,-0.0228392996147036,-0.0219099629660749
AWCON,-0.8649142589379414,-0.5993419817472775
AWCOFF,-0.0395969660268707,-0.0240780419613726

All chemical weights, structure loadings, centers, scales and scalar coordinates are exported. No component/model/feature search or Figure 4 change.

[Full comparison](figures/full_cohort_comparison.png) · [Held-out comparison](figures/held_out_comparison.png) · [Weights](figures/weight_comparison.png)
