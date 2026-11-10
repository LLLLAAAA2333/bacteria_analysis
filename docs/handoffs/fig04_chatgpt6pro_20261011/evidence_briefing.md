# Figure 4: results and next-analysis discussion
Message ID: fig04-discussion-20261011-r1
Workspace: bacteria_analysis/bacteria_analysis
Date: 2026-10-11 (Asia/Shanghai)
Status: DISCUSSION ONLY. No approved implementation plan exists. This is an initial evidence briefing, not a C2C execution record. ChatGPT advice is not authorization to execute analyses.

## User's request (verbatim)
我的第三个问题针对第四张图：
1. S相当于针对family进行加权平均后得到的值，线性回归是针对每一个neuron的，这就意味着每个neuron都有一个斜率和截距，但最终的图却不太一样：Bacteroides 仅采用ADF与ASH相减，而另一个菌属却采用对斜率向量的projection，我的第一个问题是为什么Bacteroides不采用projections
2. 为什么要针对family进行加权平均得到score，而不采用多元线性回归，将一个family作为一个自变量，但如何绘图我没有头绪
3. 如何假定关系一定是线性的？针对score，每一个神经元的拟合都是线性的吗？也许这里需要把散点图画出来看看

The user now explicitly requests a discussion with ChatGPT 6 Pro about these results and analysis directions, using codex-with-chatgpt. Please critique the assumptions and suggest bounded options; do not fit new models, run new analyses, or authorize implementation. Reply in Chinese; all proposed figure text should be English.

## Current representation and analysis (checked in source)
- Current unbinned neural representation: 40 reviewed one-second samples, neuron-specific signed rank-one time templates, RMS=1; individual SNR >=0.5 and >=2 animals per condition. Strain coefficients are averaged across available blocks and then normalized to unit length across 13 neuron coordinates. These are not raw calcium values. Screening can produce zeros; zero does not establish physiological absence. Unit normalization can couple coordinates; template signs are conventional and do not alone imply excitation/inhibition.
- Chemistry: 162 complete, positive, QC RSD <=0.30 reported annotations across 106 strains, log2(c/(1 ng/mL)), no +1 or imputation. Current local cases: 29 Bacteroides strains, 11 Bifidobacterium strains; all retained.
- Within each training genus/fold, standardize each chemical annotation by training mean and sample SD. Cluster using Pearson distance 1-r, average linkage, cut distance 0.5. Eligible chemical groups need >=3 annotations and >=3 Mass-column families. Family denotes a measurement/annotation grouping, not a confirmed unique molecule or biochemical pathway.
- For a selected group, X_if = mean of annotation z-values within family f; S_i = mean_f X_if. Equal family weights and then equal weights within family. S is NOT divided by its own SD.
- Each neuron gets u_ij = alpha_j + beta_j*S_i. All neurons use the SAME S in each genus; coordinates are not individually variance standardized. Predictions are not renormalized to a unit vector.
- Bacteroides main selection: maximize training r^2 for fixed unit ADF-ASH; then fit all13 coordinates on that selected S for support. This fixed contrast was chosen after earlier neural exploration/reliability work, before that specific chemical-state search; it is not an externally preregistered or independent discovery. Bifidobacterium selection: minimize total SSE over all13 coordinates. Bacteroides all13 is a separate saved support task.
- Current full-data main groups: Bacteroides 14 annotations /13 families; Bifidobacterium 21 annotations /20 families. Bacteroides all13 support selects a DIFFERENT group (3 annotations). Local state IDs are not comparable between folds.
- Current main top-left y = u_ADF-u_ASH. Top-right y = (u-mean(u)) dot beta/||beta||. Both are computed in source for both genera, but displayed differently. Fixed ADF-ASH itself is a fixed-direction projection up to centering and normalization. For a fixed S, the in-sample OLS slope of the fitted-direction projection vs S equals ||beta|| >=0; positive orientation is constructed, but high R^2 is not guaranteed.
- Main lower panels show OBSERVED score-rank-third means minus observed genus mean, not fitted response values. Groups are approximately equal count, not equally spaced concentration bins. The chosen S used neural data, so these displays are post-selection descriptions.
- Leave-one-strain-out and leave-one-recorded-species-out validation recompute chemical scaling, grouping, selection and all regressions per fold. Neural representation and global chemical QC are fixed, so this is internal chemical prediction validation, not fully nested validation from raw neural measurements, not an independent experiment, and not causal/dose-response evidence.
- DO NOT substitute numerical results from the old 8-time-bin reports for these current 40-point outputs. Current performance and coordinate tables are included below.

## Codex's provisional explanation to challenge
- Mixed readouts reflect history and scientific objectives, not a mathematical inability to project Bacteroides. Replotting a fixed score is different from changing its selection objective.
- Equal-score regression imposes gamma_jf=beta_j/F on the family-level multiple-regression coefficients. It describes shared state variation and loses distinct/contrasting family contributions. Equal coefficient weights do not mean equal variance or causal contributions.
- Freely fitting every family plus intercept uses 14 coefficients/neuron for n=29 Bacteroides, and 21 for n=11 Bifidobacterium. The latter cannot have uniquely identified unregularized coefficients; multiple outputs do not create more independent strains. Correlated predictors can make the former unstable too. Ridge/low-dimensional models are possible alternatives, NOT yet run or approved.
- Every current regression is a line, but fitting a line does not validate linearity. Scatter and residual inspection is appropriate before expanding model complexity.
- Provisional visual impressions only: Bacteroides ADF/ASH have opposite overall slopes, with possible uneven behavior across the score range; many other coordinates have weak trends. Bifidobacterium AWA/AWCOFF show a stronger association, but low/high score clustering and sparse central coverage do not separate a continuous gradient from between-group differences. Some apparent slopes may depend on a few nonzero values. Please inspect the actual attachments rather than accepting these impressions.

## What was actually done in the last Codex turn
Added poster/src/poster_analysis/local_state_diagnostics.py, a notebook-callable plotting helper; generated four supporting figures from the existing saved scores and OLS parameters. All 26 neuron/genus scatter panels, corresponding residual panels, cached SSE and residual identities were checked; no model refit or notebook execution. The check is executor-reported, not independently reproduced by this briefing. Original source hashes were unchanged. No full dataset/raw data are attached.

## Questions for your review
1. Does the explanation correctly distinguish fixed contrast, fitted direction, full-vector prediction, and state-selection target? What must the main figure make explicit? Is symmetric plotting scientifically better, or potentially misleading given the different validation outcomes?
2. Given n, family counts and covariation, what exactly can an equal-weight score answer, and what would family-level multivariable modeling add or fail to identify? Avoid equating predictive coefficients with independent causal effects. What modest alternative, if any, is worth discussing first?
3. Inspect the attached scatter AND residual images. What visible observations are justified? Which apparent shapes could instead arise from screened zeros, unit normalization, species structure, leverage, or poor score coverage? Do not diagnose thresholds/nonlinearity from sparse plots alone.
4. Recommend a SMALL prioritized next step (not an end-to-end pipeline), with an explicit scientific question, inputs, reasonable options, clear limitations and a stop/decision rule. Separate already-supported descriptions, untested hypotheses and choices that require the investigator's decision. If suggesting a linear/nonlinear comparison, explain what fair validation would need without executing it. Do not default to adding flexibility just because it is possible.
5. Explain how a family-level model could be plotted honestly (prediction, coefficient uncertainty/stability, conditional plots) without forcing a new opaque projection. Which plots belong in supporting material?
6. Name the exact attachments, code excerpts and tables you actually inspected, and state what remains unverified. Do not claim repository access or tests you did not perform. The local project has no active MCP connection; this is selected-file transfer only.

## Attached images
- fig04_local_chemical_states.png: current main figure.
- fig04_score_neurons_bacteroides_scatter.png and fig04_score_neurons_bifidobacterium_scatter.png: all strains and all13 neurons; lines are SAVED full-data fits.
- fig04_score_neurons_bacteroides_residuals.png and fig04_score_neurons_bifidobacterium_residuals.png: observed minus saved predictions.
For diagnostics: each panel has its own y-axis limits, no neuron standardization; colors are existing score-rank thirds. Data points may overlap; no jitter. These are descriptive after state selection, not held-out predictions.


## Table: poster/tables/fig04_performance_summary.csv
```csv
task,scheme,error_improvement
Bifidobacterium: all13 objective,leave_one_strain_out,0.1576820057216519
Bifidobacterium: all13 objective,leave_one_recorded_species_out,0.1808358922909304
Bacteroides: all13 objective,leave_one_strain_out,-0.0543742289828306
Bacteroides: all13 objective,leave_one_recorded_species_out,-0.1571145918034591
Bacteroides: fixed ADF-ASH objective,leave_one_strain_out,0.2316633043540209
Bacteroides: fixed ADF-ASH objective,leave_one_recorded_species_out,0.2003480022688277
```


## Table: poster/data/prepared/local_states_unbinned/population_performance.csv
```csv
genus,objective,scheme,neuron,target,sse_model,sse_training_mean,sse_training_mean_baseline,error_improvement
Bifidobacterium,all13,leave_one_strain_out,all13,all13,5.049117874299617,5.994313203085996,5.994313203085996,0.1576820057216519
Bifidobacterium,all13,leave_one_strain_out,ADF,ADF,0.6260675774392762,0.6710621483520235,0.6710621483520235,0.0670497822343932
Bifidobacterium,all13,leave_one_strain_out,ADL,ADL,0.0284172272528478,0.0227074372839477,0.0227074372839477,-0.2514502141964077
Bifidobacterium,all13,leave_one_strain_out,ASEL,ASEL,0.1320319652084083,0.1107145719029188,0.1107145719029188,-0.1925436998860623
Bifidobacterium,all13,leave_one_strain_out,ASER,ASER,0.0652773495911247,0.0541914976427334,0.0541914976427334,-0.2045681044188267
Bifidobacterium,all13,leave_one_strain_out,ASG,ASG,0.0198498094536422,0.0180146800367678,0.0180146800367678,-0.1018685545970805
Bifidobacterium,all13,leave_one_strain_out,ASH,ASH,0.9373218260108204,0.9800335448523024,0.9800335448523024,0.0435818947890389
Bifidobacterium,all13,leave_one_strain_out,ASI,ASI,0.0703777820746219,0.0598631754589294,0.0598631754589294,-0.175643983719278
Bifidobacterium,all13,leave_one_strain_out,ASJ,ASJ,0.4128875235387986,0.3623244503834012,0.3623244503834012,-0.1395519212183804
Bifidobacterium,all13,leave_one_strain_out,ASK,ASK,0.1282590674823784,0.138349448345025,0.138349448345025,0.0729340158804427
Bifidobacterium,all13,leave_one_strain_out,AWA,AWA,0.8421425181489878,1.1816094073342682,1.1816094073342682,0.2872919655837235
Bifidobacterium,all13,leave_one_strain_out,AWB,AWB,0.5231426422227976,0.4330510943290769,0.4330510943290769,-0.2080390722330325
Bifidobacterium,all13,leave_one_strain_out,AWCOFF,AWCOFF,0.2467396195201365,1.043540516382174,1.043540516382174,0.763555304612846
Bifidobacterium,all13,leave_one_strain_out,AWCON,AWCON,1.0166029663557752,0.918851230782428,0.918851230782428,-0.1063847250768861
Bifidobacterium,all13,leave_one_recorded_species_out,all13,all13,5.290492376272419,6.4584035439103555,6.4584035439103555,0.1808358922909304
Bifidobacterium,all13,leave_one_recorded_species_out,ADF,ADF,0.606369135275997,0.679672369411465,0.679672369411465,0.107850837307013
Bifidobacterium,all13,leave_one_recorded_species_out,ADL,ADL,0.0327330250674796,0.0246998081615353,0.0246998081615353,-0.3252339796895351
Bifidobacterium,all13,leave_one_recorded_species_out,ASEL,ASEL,0.1088332319758258,0.1149630918698134,0.1149630918698134,0.0533202421254401
Bifidobacterium,all13,leave_one_recorded_species_out,ASER,ASER,0.0584049503083941,0.0528385994155439,0.0528385994155439,-0.1053462990014972
Bifidobacterium,all13,leave_one_recorded_species_out,ASG,ASG,0.0214872353065519,0.0188501578108453,0.0188501578108453,-0.13989683917603
Bifidobacterium,all13,leave_one_recorded_species_out,ASH,ASH,1.0295633067660768,1.056262129924533,1.056262129924533,0.0252767020629279
Bifidobacterium,all13,leave_one_recorded_species_out,ASI,ASI,0.0771488237275708,0.0609091720141409,0.0609091720141409,-0.266620792508222
Bifidobacterium,all13,leave_one_recorded_species_out,ASJ,ASJ,0.4517229408834318,0.3533970353039301,0.3533970353039301,-0.2782307030248261
Bifidobacterium,all13,leave_one_recorded_species_out,ASK,ASK,0.1082077841427282,0.1328875852743752,0.1328875852743752,0.1857193889157532
Bifidobacterium,all13,leave_one_recorded_species_out,AWA,AWA,0.8788621561765085,1.2686349178999623,1.2686349178999623,0.3072379265491644
Bifidobacterium,all13,leave_one_recorded_species_out,AWB,AWB,0.5234617843423718,0.4101737204765506,0.4101737204765506,-0.2761953245912492
Bifidobacterium,all13,leave_one_recorded_species_out,AWCOFF,AWCOFF,0.3106009372350494,1.2628408012695604,1.2628408012695604,0.754045848912392
Bifidobacterium,all13,leave_one_recorded_species_out,AWCON,AWCON,1.0830970650644332,1.0222741550781005,1.0222741550781005,-0.0594976501011961
Bacteroides,all13,leave_one_strain_out,all13,all13,5.88061004638309,5.577346149721619,5.577346149721619,-0.0543742289828306
Bacteroides,all13,leave_one_strain_out,ADF,ADF,1.118703953393133,1.0605137177476736,1.0605137177476736,-0.0548698566285823
Bacteroides,all13,leave_one_strain_out,ADL,ADL,0.0309524993278581,0.0291928765083738,0.0291928765083738,-0.0602757600464471
Bacteroides,all13,leave_one_strain_out,ASEL,ASEL,0.1246951646238454,0.1196122521902904,0.1196122521902904,-0.042494914529898
Bacteroides,all13,leave_one_strain_out,ASER,ASER,0.2173685017302789,0.2188233788009315,0.2188233788009315,0.0066486363505799
Bacteroides,all13,leave_one_strain_out,ASG,ASG,0.0225999704113555,0.0205479955439593,0.0205479955439593,-0.0998625322361141
Bacteroides,all13,leave_one_strain_out,ASH,ASH,0.9593142434158995,0.8942054536178586,0.8942054536178586,-0.0728118907513009
Bacteroides,all13,leave_one_strain_out,ASI,ASI,0.0393517263711498,0.0351155224323139,0.0351155224323139,-0.1206362214032625
Bacteroides,all13,leave_one_strain_out,ASJ,ASJ,0.1335001148646581,0.1234944048904377,0.1234944048904377,-0.0810215651721006
Bacteroides,all13,leave_one_strain_out,ASK,ASK,0.1843517780318575,0.184379364261866,0.184379364261866,0.0001496166890417
Bacteroides,all13,leave_one_strain_out,AWA,AWA,0.679107656537605,0.6537610164586731,0.6537610164586731,-0.0387704978437393
Bacteroides,all13,leave_one_strain_out,AWB,AWB,1.7607068936222654,1.6520862590254637,1.6520862590254637,-0.0657475564628662
Bacteroides,all13,leave_one_strain_out,AWCOFF,AWCOFF,0.4586813753658883,0.4390770623621067,0.4390770623621067,-0.0446489117384454
Bacteroides,all13,leave_one_strain_out,AWCON,AWCON,0.1512761686872955,0.1465368458816699,0.1465368458816699,-0.0323421920071391
Bacteroides,all13,leave_one_recorded_species_out,all13,all13,6.593891647649022,5.698564078577467,5.698564078577467,-0.1571145918034591
Bacteroides,all13,leave_one_recorded_species_out,ADF,ADF,1.3127069550585584,1.08314359520424,1.08314359520424,-0.2119417599575348
Bacteroides,all13,leave_one_recorded_species_out,ADL,ADL,0.0276215868048654,0.028523507388506,0.028523507388506,0.0316202552286397
Bacteroides,all13,leave_one_recorded_species_out,ASEL,ASEL,0.1210653527767029,0.1240462514460163,0.1240462514460163,0.02403054211284
Bacteroides,all13,leave_one_recorded_species_out,ASER,ASER,0.2246676524316875,0.2231291401816397,0.2231291401816397,-0.0068951650546194
Bacteroides,all13,leave_one_recorded_species_out,ASG,ASG,0.0204464008303146,0.0205213268047167,0.0205213268047167,0.0036511271963565
Bacteroides,all13,leave_one_recorded_species_out,ASH,ASH,0.9744677459560462,0.9086881716905468,0.9086881716905468,-0.0723896010917819
Bacteroides,all13,leave_one_recorded_species_out,ASI,ASI,0.037612744468868,0.0372467172234509,0.0372467172234509,-0.0098271008212937
Bacteroides,all13,leave_one_recorded_species_out,ASJ,ASJ,0.1578205717440309,0.1277845089304205,0.1277845089304205,-0.2350524571798071
Bacteroides,all13,leave_one_recorded_species_out,ASK,ASK,0.2046047768078693,0.1929599904284187,0.1929599904284187,-0.0603481911125527
Bacteroides,all13,leave_one_recorded_species_out,AWA,AWA,0.9718037035956985,0.6641320508672734,0.6641320508672734,-0.4632687916908153
Bacteroides,all13,leave_one_recorded_species_out,AWB,AWB,1.9140246132163357,1.7006152381905764,1.7006152381905764,-0.1254895112270209
Bacteroides,all13,leave_one_recorded_species_out,AWCOFF,AWCOFF,0.4625870503082062,0.4414335560370129,0.4414335560370129,-0.0479199960716616
Bacteroides,all13,leave_one_recorded_species_out,AWCON,AWCON,0.1644624936498387,0.146340024184648,0.146340024184648,-0.1238380925940279
```


## Table: poster/tables/fig04_neural_slopes.csv
```csv
neuron,intercept,slope,genus_mean,sse_model,sse_mean,pearson_r,score_iqr,iqr_effect,genus
ASK,0.1057999852402054,-0.0163944457453099,0.1057999852402054,0.1668566797122735,0.1718827842821676,-0.171001362181884,0.943770791834304,-0.0154725990427357,Bacteroides
ADL,0.0159841791402584,-0.0027056883025892,0.0159841791402584,0.0270773898943437,0.0272142867806956,-0.0709248305238955,0.943770791834304,-0.0025535495917914,Bacteroides
ASI,-0.0340705214035156,0.0015814305116908,-0.0340705214035156,0.0326887498839717,0.0327355167502189,0.0377971917932488,0.943770791834304,0.0014925079262493,Bacteroides
AWA,0.0035981047834354,-0.0235648708986555,0.0035981047834353,0.5990673277959401,0.6094514113003565,-0.1305312636631704,0.943770791834304,-0.0222398368674972,Bacteroides
AWB,0.2636432242719765,0.0081693426233971,0.2636432242719765,1.5388657130632517,1.5401137063923462,0.0284662159057842,0.943770791834304,0.0077099869564492,Bacteroides
ASG,0.0062423944136961,0.0034327527830124,0.0062423944136961,0.0189349701200149,0.0191553252157718,0.1072548115576713,0.943770791834304,0.003239731812195,Bacteroides
ADF,0.5399483388872105,0.0930953123946814,0.5399483388872106,0.8265692004175971,0.9886358557838006,0.4048821738411439,0.943770791834304,0.0878606366947903,Bacteroides
ASH,0.5026911679773376,-0.1205888075521698,0.5026911679773375,0.5616725567304868,0.8335993764998825,-0.5711462520396918,0.943770791834304,-0.1138081943898658,Bacteroides
ASJ,-0.0862747558362218,0.0032632323115375,-0.0862747558362218,0.1149252629396536,0.1151243917171262,0.0415894655509946,0.943770791834304,0.003079743342599,Bacteroides
ASEL,-0.0952721082021451,0.0012872350426057,-0.0952721082021451,0.1114743724104412,0.1115053575709722,0.016669746976951,0.943770791834304,0.0012148548354369,Bacteroides
ASER,-0.1537787066061289,0.0258557451688566,-0.1537787066061288,0.1914910924233949,0.2039923055647209,0.247553565976217,0.943770791834304,0.0244018970914778,Bacteroides
AWCON,-0.0280240801204193,-0.0051481780735516,-0.0280240801204193,0.1361094818832835,0.1366050977065745,-0.0602336427218981,0.943770791834304,-0.0048587000969798,Bacteroides
AWCOFF,-0.3915955567569321,0.0217172194305874,-0.3915955567569321,0.4004984237932187,0.4093179749011791,0.1467887702884473,0.943770791834304,0.0204960773784448,Bacteroides
ASK,0.0437726744040385,-0.068096914121187,0.0437726744040385,0.0808420905131307,0.1143383870620041,-0.5412555538059356,1.4913045358038743,-0.1015532369031731,Bifidobacterium
ADL,-0.0246161390442698,-0.0114185034921107,-0.0246161390442698,0.0178246735788422,0.0187664770941716,-0.2240210234723773,1.4913045358038743,-0.0170284660498772,Bifidobacterium
ASI,-0.0474427530234766,0.0233688066032896,-0.0474427530234766,0.0455289894815503,0.0494736987263879,0.2823711411278178,1.4913045358038743,0.0348500072838093,Bifidobacterium
AWA,0.1114987278067203,0.2708206464379034,0.1114987278067205,0.4467446102669926,0.9765367002762548,0.7365605426563766,1.4913045358038743,0.4038760584221827,Bifidobacterium
AWB,0.2145241439172989,0.0387421247931265,0.2145241439172989,0.3470514814286598,0.3578934663876669,0.1740513976971464,1.4913045358038743,0.0577763064306693,Bifidobacterium
ASG,-0.01163387112922,0.0145699426001446,-0.0116338711292199,0.01335475772221,0.0148881653196428,0.3209284466383373,1.4913045358038743,0.0217282214859978,Bifidobacterium
ADF,0.0830498903031624,0.1613918654274646,0.0830498903031625,0.3664463883106826,0.554596816819854,0.5824570678487129,1.4913045358038743,0.2406844209538265,Bifidobacterium
ASH,0.5088804939708557,0.1549582394848383,0.5088804939708558,0.6364962876774545,0.8099450783903325,0.4627621740884385,1.4913045358038743,0.2310899254039224,Bifidobacterium
ASJ,-0.1099397520484823,0.0521216714488406,-0.1099397520484823,0.2798180983785435,0.2994416945317366,0.255995990295333,1.4913045358038743,0.0777292850453353,Bifidobacterium
ASEL,-0.1141614224093879,0.0279649064656804,-0.1141614224093879,0.0858506839678364,0.0914996462007594,0.2484703823014577,1.4913045358038743,0.0417041918556003,Bifidobacterium
ASER,-0.1361264194393751,-0.0006459354705493,-0.1361264194393751,0.0447833478481811,0.0447863616882094,-0.0082032737921655,1.4913045358038743,-0.0009632864970669,Bifidobacterium
AWCON,0.1152563670047565,0.0133799969842823,0.1152563670047565,0.7580880174101018,0.7593811824648166,0.0412664457039459,1.4913045358038743,0.0199536501917023,Bifidobacterium
AWCOFF,-0.404335239781861,0.2924859099626933,-0.4043352397818607,0.2444823253357448,0.8624301788282432,0.8464746204938534,1.4913045358038743,0.4361855641860882,Bifidobacterium
```


## Table: poster/tables/fig04_selected_members.csv
```csv
genus,metabolite,family,weight,state_id
Bacteroides,Indole-3-carboxylic acid,143.9 / 66.1 | C18,0.0384615384615384,L03
Bacteroides,Indoxyl sulfate,211.9 / 79.9 | C18,0.0769230769230769,L03
Bacteroides,Indole-3-carboxaldehyde,143.9 / 66.1 | C18,0.0384615384615384,L03
Bacteroides,3-Methoxytyramine,168.2 / 151.0 | C18,0.0769230769230769,L03
Bacteroides,p-Cresol,107.1 / 76.9 | C18,0.0769230769230769,L03
Bacteroides,N-Acetylmethionine,190 / 142 | C18,0.0769230769230769,L03
Bacteroides,N-Formyl-methionine,176 / 128 | C18,0.0769230769230769,L03
Bacteroides,N-Acetylphenylalanine,206 / 164 | C18,0.0769230769230769,L03
Bacteroides,2-Hydroxyphenethylamine,120 / 91 | C18,0.0769230769230769,L03
Bacteroides,N-Acetylleucine,174 / 128 | C18,0.0769230769230769,L03
Bacteroides,Adenosine-5′-diphosphate(ADP),426.0 / 159.0 | Amide,0.0769230769230769,L03
Bacteroides,"Adenosine 2',3'-cyclic phosphate",330 / 136 | Amide,0.0769230769230769,L03
Bacteroides,Cytidine 5'-diphosphate（CDP）,402 / 79 | Amide,0.0769230769230769,L03
Bacteroides,2'-Deoxycytidine 5'-monophosphate(dCMP),306 / 78.9 | Amide,0.0769230769230769,L03
Bifidobacterium,Azelaic acid,187.1 / 97.1 | C18,0.05,L02
Bifidobacterium,Methylmalonic acid,117.0 / 72.9 | C18,0.05,L02
Bifidobacterium,Vitamin B7,245.2 / 227.2 | C18,0.05,L02
Bifidobacterium,p-Cresyl sulfate,187.0 / 125.2 | C18,0.05,L02
Bifidobacterium,Lumichrome,243 / 198 | C18,0.05,L02
Bifidobacterium,Glyceraldehyde,89.0 / 44.9 | Amide,0.05,L02
Bifidobacterium,Succinic acid,117.1 / 73.0 | Amide,0.05,L02
Bifidobacterium,Alloisoleucine,132.1 / 86.1 | Amide,0.05,L02
Bifidobacterium,Vitamin B1,265.1 / 122.1 | Amide,0.05,L02
Bifidobacterium,Isoleucine,132.1 / 86.2 | Amide,0.025,L02
Bifidobacterium,Leucine,132.1 / 86.2 | Amide,0.025,L02
Bifidobacterium,Choline,104.0 / 60.1 | Amide,0.05,L02
Bifidobacterium,Phenylalanine,166.1 / 120.1 | Amide,0.05,L02
Bifidobacterium,Tyrosine,182.1 / 136.1 | Amide,0.05,L02
Bifidobacterium,5-Methoxytryptamine,191.1 / 130.0 | Amide,0.05,L02
Bifidobacterium,Glucuronolactone,175 / 113.1 | Amide,0.05,L02
Bifidobacterium,4-Trimethylammoniobutanoic acid,146 / 87 | Amide,0.05,L02
Bifidobacterium,Histamine,112 / 68 | Amide,0.05,L02
Bifidobacterium,N-Acetylputrescine,131 / 72 | Amide,0.05,L02
Bifidobacterium,5-Aminopentanoic acid,118 / 83 | Amide,0.05,L02
Bifidobacterium,"2,6-Diaminopimelic acid",191 / 128 | Amide,0.05,L02
```


## Table: poster/tables/fig04_strain_scores.csv
```csv
strain,genus,species,chemical_score,state_id,rank_group,unit_ASK,unit_ADL,unit_ASI,unit_AWA,unit_AWB,unit_ASG,unit_ADF,unit_ASH,unit_ASJ,unit_ASEL,unit_ASER,unit_AWCON,unit_AWCOFF,unit_ADF_minus_ASH,fitted_direction_projection,plot_response
A001,Bacteroides,Bacteroides vulgatus,0.6557817755290429,L03,High,0.0797601353870941,0.0274162954815593,-0.0652821900355741,-0.0771032051416128,0.6654523447156532,0.0715205554157811,0.4266358236239813,0.4637464306933915,-0.154011994825378,-0.1563544273902448,-0.1770066984253147,0.0,-0.2411666130486967,-0.0371106070694102,0.0133582341664771,-0.0371106070694102
A002,Bacteroides,Bacteroides vulgatus,0.4122214956813612,L03,Mid,0.0638195150394262,0.0,-0.0682397781878031,0.0810259828346487,0.4852751069468978,0.0,0.5840422605229947,0.494639326370126,-0.102250724289751,-0.1478858058053578,-0.1177251582915004,0.0,-0.3424254700170953,0.0894029341528686,0.0468620517865595,0.0894029341528686
A005,Bacteroides,Bacteroides thetaiotaomicron,0.8642769389658616,L03,High,0.1445348070222996,0.0,0.0,-0.0783318729042933,0.53547491295905,0.0,0.6238562258340712,0.4840764131232692,-0.1161546143471581,-0.1075949062319637,-0.1212360287103192,0.0,-0.1514830935944898,0.1397798127108019,0.1222598058222437,0.1397798127108019
A006,Bacteroides,Bacteroides thetaiotaomicron,0.1909713309914116,L03,Mid,0.1605939069803061,0.0,-0.0605649388805722,-0.038316178525919,0.5013283144647439,0.0,0.4109407134214895,0.6086034448191601,-0.0657245729699887,-0.1752631328027722,-0.1619557469288498,0.0,-0.3423540632590473,-0.1976627313976705,-0.1388981781250873,-0.1976627313976705
A007,Bacteroides,Bacteroides thetaiotaomicron,0.053259816349514,L03,Mid,0.1505877826589599,0.065274641089797,0.0,0.0,0.4012783341295108,0.0,0.5935438832472674,0.4886921086351338,0.0,-0.1835586135461193,-0.1481278256690337,0.0,-0.4065566427643167,0.1048517746121335,0.0433576495443308,0.1048517746121335
A008,Bacteroides,Bacteroides thetaiotaomicron,-0.6334989871559115,L03,Low,0.1758819377422637,0.0,0.0,0.0,0.4527817748498198,0.0,0.3977750599024513,0.5999662070317243,-0.1097365382598029,-0.2031458547835138,-0.1277166194397026,0.0,-0.4198188650517809,-0.202191147129273,-0.1553387989267288,-0.202191147129273
A009,Bacteroides,Bacteroides cellulosilyticus,-0.054981372219071,L03,Mid,0.1329970020983134,-0.0517682626844878,0.0,0.0,0.4315928489321555,0.0,0.2747428863627434,0.643658331567216,0.0,-0.1045139698180257,0.0,0.0,-0.5409774356404989,-0.3689154452044725,-0.2489921581244434,-0.3689154452044725
A010,Bacteroides,Bacteroides salyersiae,-0.3834415253054428,L03,Low,0.2186079079164392,0.0832838617433617,0.0,0.0,0.395872481289626,0.0,0.3587286219303073,0.5623916726491257,0.0,-0.2064766887224023,-0.1503664399835853,0.0,-0.5275851140914625,-0.2036630507188184,-0.1746202852261146,-0.2036630507188184
A011,Bacteroides,Bacteroides caccae,-0.0961431711214245,L03,Mid,0.099300961322216,0.0158986792576598,-0.038029896843787,0.0,0.2231826668019039,0.0,0.5725968622275152,0.5520336850581312,-0.1041555699797678,-0.1563697252256304,-0.212546105555547,-0.0020137019785815,-0.474912248193804,0.0205631771693839,-0.0419792021665402,0.0205631771693839
A013,Bacteroides,Bacteroides uniformis,0.0787646472764904,L03,Mid,0.2895008864372432,0.0,0.0,-0.227076630880864,0.3624333132918915,0.0,0.3855614472467454,0.5192963925298768,0.0,-0.1036874170948704,-0.2910315609867038,0.0,-0.4684983575471698,-0.1337349452831314,-0.1141755993752539,-0.1337349452831314
A014,Bacteroides,Bacteroides uniformis,-0.379513477726243,L03,Low,0.2581536537477327,0.0,0.0,-0.1641297050459975,0.4732851477861928,0.0,0.3254279218231229,0.512380173444535,-0.0208480381587851,-0.1217896293296394,-0.3337543337394675,-0.0665511430040391,-0.4276612689848143,-0.186952251621412,-0.1443180957700428,-0.186952251621412
A015,Bacteroides,Bacteroides xylanisolvens,-0.2654923901063992,L03,Low,0.0,0.0,0.0,0.5464788889670773,0.3018056876228183,0.0,0.1810288546565981,0.62374366280716,0.0,0.0,-0.2948890700478036,0.0,-0.3185702184570875,-0.4427148081505618,-0.3802670586955018,-0.4427148081505618
A016,Bacteroides,Bacteroides eggerthii,0.4756740698564605,L03,High,0.1131742098178351,0.0828137096913994,0.0,0.0,0.1452931694543313,0.0,0.6994701146632862,0.6091045737949843,-0.0481561683349775,-0.0548403681114687,-0.1384142301310745,0.0,-0.2728948110134117,0.0903655408683019,0.0243583592620047,0.0903655408683019
A017,Bacteroides,Bacteroides eggerthii,-0.126642985082722,L03,Mid,0.0946509089873307,0.0,0.0,0.0,0.0,0.0,0.6045428146348721,0.6866671478779952,-0.0729591126819634,-0.0743416481986835,-0.2030798719023685,0.0,-0.3193215801886863,-0.082124333243123,-0.1116662385145619,-0.082124333243123
A019,Bacteroides,Bacteroides fluxus,-0.0127426617539962,L03,Mid,0.036482036385944,0.0,0.0,-0.203406991346934,0.0760480031420001,0.0,0.4133411026576761,0.551453102042323,0.0,-0.1329054956264253,-0.1844193684777922,0.0,-0.6518324884313604,-0.1381119993846468,-0.1223701137822768,-0.1381119993846468
A020,Bacteroides,Bacteroides fluxus,-1.0646446077109673,L03,Low,0.1838741630149314,0.0,0.0,-0.1132966729476889,0.0,0.0,0.2083383731547454,0.850809271689356,-0.1026376647891107,-0.1073856156194392,-0.191816286189006,0.0,-0.3566696135508796,-0.6424708985346106,-0.4645582345132008,-0.6424708985346106
A021,Bacteroides,Bacteroides stercoris,-0.8399267566605817,L03,Low,0.0673658713784601,0.0,-0.1108177899279939,0.0,0.269894796686344,0.0,0.7138379373206535,0.3818559771522257,-0.2678378224028768,0.0,-0.1553707902062922,0.0,-0.3988512077537233,0.3319819601684277,0.1924645838811311,0.3319819601684277
A022,Bacteroides,Bacteroides stercoris,-1.4514266244296212,L03,Low,0.1647242079036805,0.06337622820877,-0.0740602933885277,0.0,0.2030457700655714,0.0619465459005597,0.56184674842411,0.6541971662724502,-0.1588939569384325,-0.0940395067646421,-0.1416170833294336,-0.0932946366813502,-0.3343707458783285,-0.0923504178483402,-0.1002770335369939,-0.0923504178483402
A023,Bacteroides,Bacteroides stercoris,-2.5352902979593916,L03,Low,0.0491523627510081,0.0,-0.0642045699108304,0.0,0.1762438791718617,0.0,0.5800565045619509,0.6255851863237226,-0.1187171361466494,-0.0935492563206112,-0.2040524127574535,-0.0095174855312612,-0.4123158355007965,-0.0455286817617717,-0.0802272476322146,-0.0455286817617717
A024,Bacteroides,Bacteroides nordii,0.9444974342310504,L03,High,0.0081437689032502,0.0,-0.0421075829061642,-0.1161071461224662,0.2280451333483697,0.0,0.8545162802746297,0.2249281472620427,-0.1762120977774975,-0.0628582510849365,-0.0767537244445179,0.0,-0.3331537726507664,0.629588133012587,0.438734878503893,0.629588133012587
A025,Bacteroides,Bacteroides ovatus,0.7723823387622867,L03,High,0.0,0.0191783593328064,-0.0229560727418873,0.0,0.3321056393548767,0.0,0.8395865480096438,0.1536570240391791,-0.157716377627135,-0.112963716989305,-0.1506430311593715,-0.1063749610950335,-0.2977428229499653,0.6859295239704647,0.4691175289406364,0.6859295239704647
A026,Bacteroides,Bacteroides massiliensis,0.6291950652357172,L03,High,0.0,0.0,-0.0601611310387121,0.0,0.5995217250752094,0.0,0.6772126887469806,0.2705913431215723,-0.0728529856167809,-0.0594103757425835,-0.1456835952666724,0.0,-0.2739649220498112,0.4066213456254083,0.3019048052642881,0.4066213456254083
A038,Bacteroides,Bacteroides caccae,0.1066278479594804,L03,Mid,0.1318343284882367,0.0495970137648685,0.0,0.0,0.3886892663470536,0.0,0.5305514820838235,0.4770246899853711,-0.0373923192439311,0.0,-0.1293154943358843,-0.3369379060636587,-0.4340451994100777,0.0535267920984524,0.027816260855585,0.0535267920984524
A040,Bacteroides,Bacteroides fragilis,-0.5475284617949868,L03,Low,0.0,0.0630949201210483,-0.0747847016925964,0.2724264578482815,0.0,0.0128318783946244,0.6311473580698255,0.6781489086959334,-0.0897497329774399,0.0,0.0,-0.0021846958928741,-0.2230531998853639,-0.0470015506261078,-0.0752980034257276,-0.0470015506261078
A041,Bacteroides,Bacteroides kribbi,0.5642573141080609,L03,High,0.1300534458660386,0.0453757490607132,-0.0579890505720223,0.0,0.1624545148100148,0.0,0.8736114174261128,0.1971936483671849,-0.1052282032581325,-0.1057313104578096,-0.1557405701622361,0.0,-0.3204426464548759,0.6764177690589279,0.4268774091134371,0.6764177690589279
A044,Bacteroides,Bacteroides coprophilus,-0.2238286743178131,L03,Low,0.1030060880628248,0.0,-0.0659957128623633,0.1299134728930686,0.3498880618234963,0.0,0.3956634621532847,0.3053903832663742,-0.106727692985471,-0.0748630822087973,-0.2829472166344063,-0.0815753284553069,-0.7015791764610629,0.0902730788869105,-0.0108852323584676,0.0902730788869105
A045,Bacteroides,Bacteroides massiliensis,0.4290581380239573,L03,Mid,0.0,0.0,-0.0533927358453414,0.203502282253887,-0.2271454992888746,-0.0553157811096647,0.4708530291409431,0.6850133937635338,-0.1155530868077267,0.0,0.0,0.0429348569783308,-0.4415192871078959,-0.2141603646225906,-0.2077784780684168,-0.2141603646225906
A048,Bacteroides,Bacteroides salyersiae,0.906027109145449,L03,High,0.1337550298220841,0.0,-0.0617873662992575,0.0,-0.2980656667789556,0.0,0.6728791577299313,0.4841536693701266,-0.0887134248397547,0.0,0.0,-0.0635276810213927,-0.4363161665307131,0.1887254883598047,0.0812820124564636,0.1887254883598047
A049,Bacteroides,Bacteroides kribbi,1.532106671228461,L03,High,0.0782446542320391,0.0,-0.06767130956852,-0.1112336431615614,0.0098717768857576,0.0900462393958864,0.7961662478773491,0.1890423895895636,-0.1097380839919226,-0.1233623399869677,-0.1633732288034005,-0.0936556407469936,-0.4861882794830491,0.6071238582877855,0.3832563786445208,0.6071238582877855
A178,Bifidobacterium,Bifidobacterium longum,0.7096565407961277,L02,High,0.0,0.0,0.0,0.5228571767250716,0.4022682760499476,0.0,0.1799789187449345,0.6899955814715367,0.0,-0.0784042221502833,-0.1754001444900658,0.0,-0.139290561237737,-0.5100166627266022,0.5314982477456233,0.5314982477456233
A179,Bifidobacterium,Bifidobacterium pseudocatenulatum,0.5468094993909915,L02,Mid,-0.0072296340415325,-0.0667937428958451,0.0,0.6360432022147109,0.379114909476852,0.0,0.2207447972278886,0.5941438101099179,0.0,-0.0946757246655865,-0.1466489288551032,0.0,-0.1224856108283292,-0.3733990128820292,0.5894893274930609,0.5894893274930609
A184,Bifidobacterium,Bifidobacterium longum,0.1675428663084235,L02,Mid,0.0233021125492335,0.0,-0.1215662290318781,-0.0795508364599704,0.2497546760815723,0.0,0.0,0.3154766168027448,-0.2106464993047416,-0.1648854415517317,-0.0678404873157001,0.8433215580070607,-0.1705716727084952,-0.3154766168027448,-0.0486385568467675,-0.0486385568467675
A187,Bifidobacterium,Bifidobacterium pseudocatenulatum,1.0968382218966222,L02,High,-0.0350273403790247,0.0,0.0,0.5200356447432847,0.0,0.0,0.0,0.7159753854340186,-0.2097442234573941,-0.205482635594846,-0.1699648259124722,0.1513980486078383,-0.2787294335023641,-0.7159753854340186,0.3347038505977233,0.3347038505977233
A189,Bifidobacterium,Bifidobacterium stercoris,1.034323429616825,L02,High,0.0,-0.1110989708735795,-0.0700270186009772,0.1933122333542136,0.4619691191315525,0.0,0.725960407665193,0.411994897501581,0.0,-0.046030044625538,-0.1352241379707666,0.0,-0.1216778828637157,0.3139655101636119,0.4541884383227284,0.4541884383227284
A199,Bifidobacterium,Bifidobacterium longum,0.6880525109035047,L02,Mid,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.9743580506079746,0.0,0.0,-0.0811616040520463,0.0,-0.2098551482407003,-0.9743580506079746,0.1886689570239074,0.1886689570239074
A253,Bifidobacterium,Bifidobacterium adolescentis,-0.9253567967187026,L02,Low,0.0,0.0,0.0,0.0,-0.0203083640786745,0.0,-0.0216877410830427,0.8277184544915223,-0.0851480557622589,-0.2243628350388744,-0.2293912435199233,0.0,-0.451431231284387,-0.849406195574565,-0.0423743489461108,-0.0423743489461108
A255,Bifidobacterium,Bifidobacterium animalis,-0.8223994969179521,L02,Low,0.0,0.0,-0.1630089428103672,-0.2865508436577547,-0.0144044330125744,-0.1279725824214199,-0.0537041213765436,0.5141492201330327,-0.1853344918976089,-0.2102636865947944,-0.1740232187299638,0.0,-0.7061550136904124,-0.5678533415095763,-0.5036168441766596,-0.5036168441766596
A257,Bifidobacterium,Bifidobacterium bifidum,-0.9905924545643268,L02,Low,0.3149012862924368,0.0,0.0,-0.1380530941581119,0.3614807340639996,0.0,0.0,0.0915387215784649,-0.0598657498417477,-0.2316710562816129,0.0,0.0,-0.8279344648668271,-0.0915387215784649,-0.6051815659234315,-0.6051815659234315
A258,Bifidobacterium,Bifidobacterium bifidum,-0.7423737977213419,L02,Mid,0.0,-0.0928848157175434,0.0,0.0,0.3235653311205011,0.0,-0.1377434678436418,0.101911207857637,0.0819019308126977,0.0,-0.2068471985877967,-0.1223908708192447,-0.8904187302561887,-0.2396546757012789,-0.5371433238853318,-0.5371433238853318
A260,Bifidobacterium,Bifidobacterium longum,-0.762500522990164,L02,Low,0.1855529940233109,0.0,-0.1672680928150207,-0.1416074768875177,0.2163253342571119,0.0,0.0,0.360423487690983,-0.5405001830822521,0.0,-0.1108888243992884,0.3954913012566681,-0.5291378881213116,-0.360423487690983,-0.3615941814047417,-0.3615941814047417
```


## Code excerpt: poster/src/poster_analysis/local_states.py, lines 67-160
```python
def family_weights(member_metadata):
    """Equal mass-column-family weight, then equal annotation weight per family."""
    family = member_metadata["family"]
    counts = family.value_counts()
    return pd.Series([1 / (len(counts) * counts[f]) for f in family],
                     index=member_metadata.index, name="weight")


def score_state(log_frame, members, means, sds, weights):
    """Transform rows with fixed training statistics and selected member weights."""
    members = list(members)
    means, sds, weights = map(pd.Series, [means, sds, weights])
    if (sds.loc[members] <= 1e-12).any():
        raise ValueError("State contains constant training features")
    z, _, _ = standardize_chemistry(log_frame.loc[:, members], means.loc[members], sds.loc[members])
    return (z @ weights.loc[members]).rename("chemical_score")


def fit_ols(score, responses):
    """Unscaled coordinate-wise OLS with one shared predictor and an intercept.

    Returns coefficients and training diagnostics indexed by response name.
    This accepts any named response DataFrame, including a single contrast.
    """
    if isinstance(responses, pd.Series):
        responses = responses.to_frame()
    score = score.reindex(responses.index) if isinstance(score, pd.Series) else pd.Series(score, index=responses.index)
    x, y = score.to_numpy(float), responses.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("OLS inputs must be finite and aligned")
    dx, dy = x - x.mean(), y - y.mean(axis=0)
    xx = float(dx @ dx)
    slope = dx @ dy / xx if xx > 1e-24 else np.zeros(y.shape[1])
    intercept = y.mean(axis=0) - slope * x.mean()
    prediction = intercept + x[:, None] * slope
    mean_sse, sse = np.sum(dy ** 2, axis=0), np.sum((y - prediction) ** 2, axis=0)
    denominator = np.sqrt(xx * mean_sse)
    r = np.divide(dx @ dy, denominator, out=np.zeros(y.shape[1]), where=denominator > 1e-24)
    iqr = float(np.quantile(x, .75) - np.quantile(x, .25))
    return pd.DataFrame({"intercept": intercept, "slope": slope,
                         "genus_mean": y.mean(axis=0), "sse_model": sse, "sse_mean": mean_sse,
                         "pearson_r": r, "score_iqr": iqr, "iqr_effect": slope * iqr},
                        index=pd.Index(responses.columns, name="neuron"))


def select_state(log_frame, metadata, unit, *, objective="all13"):
    """Discover chemical groups and select one using a stated neural objective.

    ``all13`` minimizes summed SSE over unscaled unit coordinates.
    ``adf_minus_ash`` maximizes contrast r² (the historical anchor rule).
    Exact ties use sorted member names. There is no component/grid search.
    """
    if not log_frame.index.equals(unit.index):
        raise ValueError("Chemical and neural indices must agree")
    if objective not in ["all13", "adf_minus_ash"]:
        raise ValueError("Choose all13 or adf_minus_ash")
    targets = unit if objective == "all13" else (unit.ADF - unit.ASH).rename("ADF_minus_ASH").to_frame()
    axes = fit_axes(log_frame, metadata)
    rows, models = [], {}
    for state, members in axes["module_members"].items():
        model = fit_ols(axes["train_scores"][state], targets)
        models[state] = model
        total, null = float(model.sse_model.sum()), float(model.sse_mean.sum())
        rows.append({"state_id": state, "n_annotations": len(members),
                     "n_families": int(metadata.loc[members, "family"].nunique()),
                     "sse_model_total": total, "sse_mean_total": null,
                     "apparent_sse_improvement": 1 - total / null if null > 0 else 0,
                     "selection_value": total if objective == "all13" else -float(model.pearson_r.iloc[0] ** 2),
                     "members_json": json.dumps(members)})
    ranked = sorted(rows, key=lambda row: (row["selection_value"], tuple(sorted(json.loads(row["members_json"])))))
    selected = ranked[0]["state_id"] if ranked else None
    candidates = pd.DataFrame(rows)
    if not candidates.empty:
        candidates["selected"] = candidates.state_id.eq(selected)
    score = axes["train_scores"][selected] if selected else pd.Series(0., index=log_frame.index)
    return {"axes": axes, "state_id": selected, "objective": objective, "candidates": candidates,
            "score": score.rename("chemical_score"), "model": fit_ols(score, unit),
            "selection_model": models.get(selected, fit_ols(score, targets)),
            "mean_fallback": selected is None}


def fit_one_fold(log_frame, metadata, unit, train_ids, test_ids, *, objective="all13"):
    """Explicit train-only chemical scales, groups, selection and response fitting."""
    train_ids, test_ids = list(train_ids), list(test_ids)
    if set(train_ids) & set(test_ids):
        raise ValueError("Training and test rows overlap")
    fitted = select_state(log_frame.loc[train_ids], metadata, unit.loc[train_ids], objective=objective)
    transformed = transform_axes(log_frame.loc[test_ids], fitted["axes"])
    state, model = fitted["state_id"], fitted["model"]
    score = transformed[state] if state else pd.Series(0., index=test_ids)
    predictions = pd.DataFrame(np.array(model.intercept) + score.to_numpy()[:, None] * np.array(model.slope),
                               index=test_ids, columns=unit.columns)
    baseline = pd.DataFrame(np.tile(model.genus_mean, (len(test_ids), 1)), index=test_ids, columns=unit.columns)
    return {"fitted": fitted, "score": score, "predictions": predictions, "baseline": baseline,
```


## Code excerpt: poster/src/poster_analysis/local_states.py, lines 188-221
```python

def state_display(log_frame, metadata, unit, context, fitted, genus):
    """Build compact plot data from one explicit fitted state, without refitting."""
    state, axes, model = fitted["state_id"], fitted["axes"], fitted["model"]
    if state is None:
        raise ValueError("A mean-only fallback cannot define a display state")
    members = axes["module_members"][state]
    groups = rank_thirds(fitted["score"])
    scores = context.loc[log_frame.index].copy().join(groups)
    scores["genus"], scores["state_id"] = genus, state
    scores["taxonomy_flag"] = scores.taxonomy_note.fillna("").astype(str).str.strip().ne("")
    for neuron in unit:
        scores[f"unit_{neuron}"] = unit[neuron]
    scores["unit_ADF_minus_ASH"] = unit.ADF - unit.ASH
    direction = model.slope.to_numpy()
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm else direction * 0
    scores["fitted_direction_projection"] = (unit - unit.mean()).to_numpy() @ direction
    is_contrast = fitted["objective"] == "adf_minus_ash"
    scores["plot_response"] = scores.unit_ADF_minus_ASH if is_contrast else scores.fitted_direction_projection
    scores["readout"] = "Fixed ADF-ASH contrast" if is_contrast else "Projection onto fitted 13-neuron direction"
    selected = metadata.loc[members].copy()
    selected["weight"] = axes["score_weights"][state]
    selected["training_log2_mean"] = axes["means"].loc[members]
    selected["training_log2_sample_sd"] = axes["scales"].loc[members]
    selected["state_id"] = state
    z, _, _ = standardize_chemistry(log_frame.loc[:, members], axes["means"].loc[members], axes["scales"].loc[members])
    chem = z.rename_axis(index="strain", columns="metabolite").stack().rename("z").reset_index()
    chem["rank_group"] = chem.strain.map(groups.rank_group)
    frames = {"strain_scores": scores.reset_index(), "neural_slopes": model.reset_index(),
              "selected_members": selected.reset_index(), "group_neural_means": observed_group_means(unit, groups),
              "selected_chemical_z": chem}
    for frame in frames.values():
        frame["genus"] = genus
```


## Code excerpt: poster/src/poster_analysis/chemical_axes.py, lines 41-105
```python
def fit_axes(log_frame, feature_metadata):
    """Return a dict of chemical axes learned only from log_frame training rows.

    Required input: >=2 rows of finite log2 concentration values. Zero-SD features
    are retained in means/scales but omitted from grouping. No eligible modules
    returns an n x 0 train_scores frame without inventing another axis type.
    """
    _validate_log_frame(log_frame)
    if len(log_frame) < 2:
        raise ValueError("fit_axes requires at least two training strains")
    features = log_frame.columns.tolist()
    metadata = _align_metadata(feature_metadata, features)
    means = log_frame.mean(axis=0)
    scales = log_frame.std(axis=0, ddof=1)
    retained = scales.index[scales > ZERO_SD].tolist()
    excluded = scales.index[scales <= ZERO_SD].tolist()
    z = (log_frame.loc[:, retained] - means.loc[retained]) / scales.loc[retained]
    groups = []
    feature_order = retained.copy()
    if len(retained) >= 2:
        correlations = np.corrcoef(z.to_numpy().T)
        distances = np.clip(1 - correlations, 0, 2)
        np.fill_diagonal(distances, 0)
        tree = linkage(squareform(distances, checks=False), method="average", optimal_ordering=True)
        labels = fcluster(tree, t=CUT_DISTANCE, criterion="distance")
        feature_order = [retained[i] for i in leaves_list(tree)]
        for label in sorted(set(labels)):
            members = [retained[i] for i in np.flatnonzero(labels == label)]
            if len(members) >= 3 and metadata.loc[members, "family"].nunique() >= 3:
                groups.append(members)
    groups.sort(key=lambda members: (-len(members), min(members)))
    module_members = {f"L{i:02d}": members for i, members in enumerate(groups, 1)}
    score_weights = {}
    for module, members in module_members.items():
        family = metadata.loc[members, "family"]
        counts = family.value_counts()
        score_weights[module] = pd.Series(
            [1.0 / (len(counts) * counts[f]) for f in family], index=members, name="score_weight"
        )
    fitted = {
        "means": means.copy(), "scales": scales.copy(),
        "source_features": features, "retained_features": retained, "excluded_features": excluded,
        "train_ids": log_frame.index.tolist(), "module_members": module_members,
        "score_weights": score_weights, "feature_order": feature_order,
        "parameters": {"scale_ddof": 1, "zero_sd": ZERO_SD, "correlation": "Pearson",
                       "distance": "1-r", "linkage": "average", "cut_distance": CUT_DISTANCE,
                       "min_members": 3, "min_families": 3,
                       "score_weighting": "equal family, then equal member"},
    }
    fitted["train_scores"] = transform_axes(log_frame, fitted)
    return fitted


def transform_axes(log_frame, fitted):
    """Apply training means/scales/members without refitting; preserve row order."""
    _validate_log_frame(log_frame)
    missing = [f for f in fitted["source_features"] if f not in log_frame.columns]
    if missing:
        raise ValueError(f"Missing fitted source features: {missing}")
    modules = fitted["module_members"]
    output = pd.DataFrame(index=log_frame.index, columns=list(modules), dtype=float)
    for module, members in modules.items():
        z = (log_frame.loc[:, members] - fitted["means"].loc[members]) / fitted["scales"].loc[members]
        output[module] = z @ fitted["score_weights"][module].loc[members]
    return output
```
