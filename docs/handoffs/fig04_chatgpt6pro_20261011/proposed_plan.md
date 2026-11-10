# Plan: Figure 4 两株既有证据核对

Revision: 1
Status: DRAFT — 未经研究者批准；尚未执行。

## Goal
解释Bifidobacterium longum的A178、A199在相近化学score下AWA单位化坐标差异的来源，为判断是否需要讨论新的模型提供事实依据。

## Key assumptions
现有score、化学组和神经表示保持固定。A199的零可能与筛选有关，但其逐点来源尚未核验；不能预设为生理无响应。unit坐标是相对配置，分母涉及13个神经元。

## Chosen method — proposed, not approved
仅从既有保存结果追溯这两株AWA及ASH：筛选状态与其依据、可用动物数、单位化前系数、向量范数。用原有定义核对单位化数值；保留原始记录与缺失信息。方法是已存结果核对，不是新模型比较。

## Scope and permissions
当前人类授权只涵盖与GPT-6 Pro讨论本次结果及方向，以及上传指定的6个附件。本草案的后续核对尚未获执行授权。
拟议范围仅限A178与A199及必要既有字段。不得修改原始数据，不删点、不重估模板、不重新选组、不扩展模型族、不运行完整notebook。环境安装、配置变更、OAuth、公网连接与推送不在范围内。ChatGPT建议不是授权。

## Acceptance criteria
- 两株记录可按strain及神经元明确对应，来源路径、字段和缺失项可追溯。
- 若字段可用，分别说明AWA零值来源及单位化前后数值；区分已知事实与尚不能判断的原因。
- 若字段不足，结果停止于“来源未明”，不推测缺失原因。
- 来源查清即停；不以两点差异拒绝条件均值线性，不延伸至family独立效应。

## Review milestones
执行前由研究者确认这份具体版本及范围；核对完成后回到讨论，是否扩大检查或比较模型另行决定。

## Open questions
- 研究者是否认为这两株的来源核对是当前优先问题？
- 后续科学目标更偏向整体化学状态的预测，还是共同score之外的family差异？这会决定下一轮方法，而非由图面对称性决定。

## Human confirmation
尚无。没有调用c2c plan approve或plan begin。
