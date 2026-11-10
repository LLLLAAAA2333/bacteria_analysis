"""Kami method handbook and Linux handoff; no model fitting or interim rankings."""
from pathlib import Path
import base64
import hashlib
import html
import json
import os
import subprocess
import sys

import pandas as pd
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'poster/src'))
from poster_analysis import strain_trial_methods as tm
TASK='analysis/explorations/strain_trial_methods_20261107'
TITLE='单菌识别的实现与 Linux 续跑'
skill_root=Path(os.environ.get('CODEX_HOME',str(Path.home()/'.codex')))
RUNTIME=str(skill_root/'runtimes/learn-visually/bin/python')


def assemble():
    check=json.loads((OUT/'checkpoint_verification.json').read_text())
    assert check['status']=='PASS' and check['completed_folds']==list(range(12))
    bundle=json.loads((OUT/'bundle_manifest.json').read_text())
    feature_example=json.loads((OUT/'manual_feature_example.json').read_text())
    blocks=[]
    def h(t):blocks.append(('h',t))
    def p(t):blocks.append(('p',t))
    def code(t):blocks.append(('code',t))
    def table(rows,columns):blocks.append(('table',pd.DataFrame(rows,columns=columns)))
    lead=('本机按约定完成当前一批后暂停，保留12只动物的完整检查点，余下37只由Linux续跑。'
          '比较方案仍是单条trial输入、整动物留出，交叉比较16类算法与三种响应表示。'
          '本说明给出输入结构、特征计算、选型规则、软件版本和续跑命令；完整49只动物的比较尚未完成，暂不下模型排名或解混可行性的最终结论。')
    takeaways=[f'已完成12/49只动物，覆盖{check["tested_trials"]:,}条测试trial；剩余37只使用相同的冻结划分。',
               'Amplitude为13维，5秒分段为104维，全部时间点为520维；三种输入均保留响应大小。',
               '16类算法、102个候选设置；调参只看训练动物，完整输出包含52组预测。',
               'Linux入口先核对数据、版本、划分和检查点，再自动续跑；跨平台不承诺逐位完全相同。']

    h('一次输入与一次测试分别是什么')
    p('模型每次接收一次实际菌株刺激对应的神经响应，输出一个实验来源编号。类别是106个已知来源ID，本次没有改成菌属或物种分类。一个trial的神经元必须按同一次刺激对齐，不能把不同时间、不同动物的重复编号拼成一条输入。')
    p('数据共有2,696条trial、49只动物、9个记录日期和607个动物与来源组合。每组有1至8条trial，中位数为4；实际每条观测到6至13类神经元。缺失的整段神经元曲线保留为NaN，不当成没有反应的零。左右侧与神经元类别的处理直接沿用既有缓存，ASEL与ASER等仍是独立类别。')
    p('trial决定模型一次看多少响应，动物决定训练与测试之间怎样隔离。留出一只动物时，它的全部来源和全部trial都进入测试；同一动物绝不跨两侧。训练仍保留其他动物的每条trial，因此重复次数多的动物提供更多训练行，独立动物数仍然是49。')
    table([['raw','2,696 × 13 × 40','观测 × 神经元类别 × 秒；响应单位为ΔF/F0。'],
           ['trial键','date + worm_key + segment_index','三者定义一次实际刺激；sample_id为要预测的标签。'],
           ['animal_id','date + "|" + worm_key','不同日期的同名worm不被错误合并。'],
           ['类别顺序','固定13类','ASK, ADL, ASI, AWA, AWB, ASG, ADF, ASH, ASJ, ASEL, ASER, AWCON, AWCOFF。']],
          ['对象','维度或定义','实现含义'])
    p('load_trials先检查trial键和神经元类是否重复，再按日期、动物和刺激段排列，分配稳定的record_id。随后重新平均trial，核对是否与保存的607条动物平均响应一致，容差为1e-12。这个检查用来验证对齐和输入来源，不把动物平均响应作为分类器的输入。')

    h('三种输入具体怎样计算')
    p('三种表示使用同一条40秒响应。Amplitude把每类神经元压缩成一个带符号投影系数；5秒分段保留八段均值；全部时间点保留四十个逐秒值。这里不对每条trial除以自身RMS，也不做单位长度归一化，以免在比较表示方式时同时改变响应大小的信息。')
    table([['Amplitude',13,'沿每类神经元的训练时间模板作投影。'],['5秒分段',104,'13类 × 8段，每段连续5秒取均值。'],['全部时间点',520,'13类 × 40点，按固定神经元顺序展开。']],['输入','特征数','保留的信息'])
    p('下图是一条真实ASH响应，不是模拟结果。横轴是秒数，纵轴是荧光相对基线的变化；蓝线为逐秒响应，棕色阶梯为5秒均值，绿色虚线为幅度乘以训练模板后的重建。它展示三种输入的区别，不表示重建了细菌浓度，也不是混合样本的解混结果。')
    blocks.append(('figure',feature_example['caption']))
    p('时间模板在每一次内层和外层拟合中重新学习：先把当前训练动物内部同来源的trial平均，再计算各来源、日期与神经元的跨动物均值和样本方差。只保留至少两只训练动物且SNR至少0.5的条件，对保留的条件均值作不去中心的加权SVD；来源等权，同一来源的日期等权。')
    p('SNR使用均值曲线的平均平方作为信号功率，并减去样本方差除以动物数所估计的均值噪声，再与跨动物散布比较；负的校正功率截为零。零散布时沿用原实现的确定规则。每类模板的RMS固定为1，绝对值最大的时间点取正号；无法识别模板的类别保持缺失。')
    code('''# One neuron, one trial; h is learned from training animals only.
amplitude = (response @ h) / (h @ h)

# All neurons; missing whole traces remain NaN.
bins5 = raw.reshape(n_trials, 13, 8, 5).mean(axis=-1)
bins5 = bins5.reshape(n_trials, 104)
full = raw.reshape(n_trials, 520)''')
    p('投影时只需要该trial的响应和已学到的模板，不需要知道它的真实来源。测试数据不会因真实菌株的SNR门槛而被置零。模板估计阶段先平均重复trial，分类器拟合阶段则继续使用单条trial；这两步的输入单位不同，代码中明确分开。')
    p('标准化也只使用当前拟合动物。每个训练来源获得相同总权重，在实际观测坐标上计算均值与方差；非常小的标准差按原实现设为1。大部分分类器把缺失坐标填为训练均值，标准化后就是零。观测坐标LDA另外只在测试时实际测到的坐标上计算分类分数。')

    h('怎样保证三种输入用同一套动物划分')
    p('外层共49轮，每轮留出一只动物。在该轮的48只训练动物中，按日期分别打乱动物，再依次分配到三个内部验证组。每个候选都用这三个相同的内部划分，Amplitude的模板、标准化和模型拟合都只看各自的拟合动物，内部验证动物只用来评价候选。')
    p('每条外层训练trial恰好获得一次内部留出预测。把这些预测拼回原来的trial位置后计算分层等权识别率，选择参数，再用全部48只外层训练动物重新拟合。最后才对那只留出的动物作答。并行计算不同动物只改变执行时间，不增加独立样本数。')
    code('''# Structural pseudocode; logging and validation are omitted here.
for held_out_animal in all_animals:
    outer_train, outer_test = split_whole_animal(held_out_animal)
    for fit_animals, validation_animals in fixed_inner_splits:
        templates = learn_templates(fit_animals)
        for input_type, classifier, parameters in all_102_candidates:
            fit_preprocessing_and_model(fit_animals)
            save_validation_answers(validation_animals)
    chosen = select_using_pooled_inner_answers()
    refit_on_all_outer_training_animals(chosen)
    save_outer_test_answers(outer_test)''')
    p('冻结种子为20261107。内部动物分组使用该种子加外层编号；分类器使用该种子加十倍外层编号再加内部编号，外层重拟合改为加9。split_plan.json保存49轮的留出动物及每轮三个内部验证动物名单，Linux启动时逐一重建比对；数据哈希与记录顺序也同时核对。')
    p('选型分为三个层级：分别给48个算法与输入组合选参数；给三种固定输入各选一套算法与参数；再从所有102个候选中联合选择输入与算法。因此最终有52组测试预测。联合选择得到的是训练内搜索程序的测试表现，不能把看完外层结果后挑出的最高一格称作独立验证后的最佳模型。')

    h('16类方法及固定参数范围')
    p('比较覆盖线性判别、线性分类、支持向量机、近邻、概率模型、树模型及集成、小型神经网络。每类方法在三种输入下使用相同的候选设置，共34套设置乘以三种输入，得到102个候选。它是常见方法的有限比较，不是所有算法及所有特征工程的穷尽搜索。')
    p('这里的公平比较首先指同一批动物、同一批trial和相同的内部选型规则。不同方法的容量、参数意义和计算成本并不相同；更高维输入也会改变估计难度。报告结果时应先比较实际答案和错误方向，再把分数作为辅助，不能把一次较低成绩当成该类算法的能力上限。')
    intuition={'observed_lda':'比较平均模式与共同变化；只评分观测坐标。','lda':'线性判别；缺失坐标填训练均值。',
       'ridge':'带惩罚的线性分类分数。','logistic':'线性组合得到来源相对概率。','linear_svm':'线性分界，成对区分来源。','rbf_svm':'允许弯曲分界的支持向量机。',
       'centroid':'寻找最近的来源平均响应。','knn':'相似训练trial按距离投票。','naive_bayes':'条件独立假设下组合特征分布。','qda':'各来源协方差可不同，并加收缩。',
       'tree':'按特征阈值逐步分支。','forest':'随机采样的多棵树共同投票。','extra_trees':'进一步随机化分割阈值。','hist_boost':'逐步加小树以纠正训练误差。','xgboost':'带正则化的提升树。','mlp':'一至两层隐藏单元的非线性分类。'}
    rows=[]
    for family,names in tm.FAMILIES.items():
        options=[s['params'] for s in tm.candidate_grid() if s['family']==family and s['feature']=='amplitude']
        param='；'.join(', '.join(f'{k}={v}' for k,v in s.items()) or '单一固定设置' for s in options)
        rows.append([names[0],intuition[family],param])
    table(rows,['方法','直觉','每种输入相同的候选'])
    p('表中的参数是同一种算法的不同设置。C越大，逻辑回归与SVM的正则化约束通常越弱，模型更倾向贴合训练数据；Ridge和MLP的alpha越大，正则化惩罚越强。shrinkage表示协方差收缩的程度，k表示近邻数；树的叶节点数、深度和隐藏层大小控制模型复杂度。这些数字不在不同算法之间直接比大小。')
    p('LDA采用lsqr求解和均匀来源先验。观测坐标版本复用既有实现，在协方差对角线上加1e-9乘以“平均对角元素与1的较大值”，再按测试的观测掩码取协方差子矩阵。QDA使用eigen求解、0.5或0.9的协方差收缩及1e-6的reg_param，避免每类样本少于特征数时默认SVD求解器失效。')
    p('随机森林与Extra Trees各160棵树。直方图提升50轮、最多7或15个叶节点，最小叶样本3、L2为1；XGBoost 60轮、树深2或4，hist方法、64个分箱、L2为1。两种提升方法学习率均为0.1，不使用随机抽行的早停验证，避免同动物trial进入训练与验证两侧。')
    p('MLP使用lbfgs，最多1,200次迭代和30,000次函数评价，容差1e-4；两个候选分别为64个隐藏单元与alpha为0.1，或64、32两层与alpha为1。逻辑回归使用lbfgs，最多1,500次迭代、容差1e-5。线性与RBF SVM均使用SVC成对分类，分数转为每类一列；线性核的容差为默认0.001。')
    p('线性SVM选择SVC实现来自训练集耗时与收敛检查。原LinearSVC在全部时间点输入下很慢，另一设置到1,000次迭代仍未收敛；SVC线性核在同一训练子集约0.6秒收敛且无警告。它与LinearSVC的损失函数、多分类策略不同，调整发生在读取外层成绩前，停止的旧运行记录已经保留。')
    p('支持类别平衡损失的分类器使用平衡权重，Gaussian类模型采用均匀先验；MLP与XGBoost显式接收按来源平衡的样本权重，近邻保留标准距离投票。训练没有按动物重加权，因此trial较多的动物仍贡献更多训练行。所有收敛警告保存到检查点与最终warnings.csv，不会被静默删除。')
    p('已完成的12轮保留了124条MLP达到1,200次迭代上限的警告。检查点核验通过说明保存的答案与计算规则一致，不代表所有优化都已充分收敛。Linux续跑保持当前迭代上限；解释完整结果时应同时查看这些警告，不能把这组受限设置的成绩当作神经网络的最佳能力。')

    h('评分、并列答案与输出文件')
    p('主要识别率先在每个动物与来源组合内平均trial的答对比例，再平均同来源同日期的动物，随后平均同来源的日期，最后对106个来源等权平均。它回答典型来源与动物的识别情况；直接把全部trial相加再除以2,696则是另一种计分，不能混在一起解释。')
    code('''weight_per_trial = 1.0 / (
    trials_in_this_animal_source
    * animals_in_this_source_date
    * dates_for_this_source
    * number_of_sources
)''')
    p('内层用同一权重给拼合的内部留出预测计分；每条训练trial只计一次，不再把三个内部验证折各自当成独立实验平均。参数分数差在1e-12以内时按固定候选顺序选较早者。预测分数差在1e-10以内视为并列，按来源ID顺序给出唯一答案，同时保留随机打破并列时的期望正确率作为敏感性记录。')
    p('Top-5指唯一真实来源是否进入前五个备选，不代表检测到了五种细菌。不同模型的分数没有统一概率校准，不能直接比较为信心。重复trial、共享训练动物和49轮交叉验证都不被当成新的独立重复，因此不据此计算伪独立的显著性。')
    table([['每折predictions.parquet','实际来源、预测来源、答对标记、Top-5、候选与动物信息。'],
           ['scores.npz','每条测试trial对106个来源的全部分数；其中来源ID为本程序写出的对象数组。'],
           ['inner_predictions.npz','内部留出正确性矩阵：外层训练trial数 × 102候选。'],
           ['templates.npz','三个内部拟合模板与一个外层模板，各为13 × 40。'],
           ['split_audit.csv、fold.json','准确的行索引与动物名单、所选设置、拟合耗时和警告。'],
           ['全体汇总文件','49折全部完成后才生成metrics、source_metrics及合并预测；随后独立核验。']],['文件','如何使用'])
    p('正式结果图将优先展示实际答对与答错、同一日期完整菌株面板的混淆矩阵、三种输入的成对变化和106个来源的计数。局部矩阵必须保留Other列及未展示记录的错误总数，算法总分只作辅助。目前只有部分动物完成，因此本次交付不把它们汇总成完整性能排名。')

    h('在 Linux 上直接续跑')
    p('迁移包包含五个必要的处理后输入、冻结的科学代码、动物划分、12个已完成检查点及Linux入口，不包含本机虚拟环境或原始显微图像。解压位置可以改变，路径从包的根目录推导。起步先运行check-only；它会核对输入字节、软件版本、三种输入的共同分组与已完成文件，而不拟合分类器。')
    code(f'''tar -xzf bacteria_trial_linux.tar.gz
cd bacteria_trial_linux
python3.11 -m venv .venv
source .venv/bin/activate
TRIAL_TASK={TASK}
python -m pip install -r "$TRIAL_TASK/requirements-linux.txt"
python "$TRIAL_TASK/run_linux.py" --check-only''')
    p('环境固定为Python 3.11系列，以及requirements-linux.txt中的版本。已查到这些版本对应的Linux x86_64与aarch64安装包；XGBoost使用CPU发行包，无需CUDA，其预编译包要求glibc至少2.28。这里在Mac上验证了同一入口的检查模式，尚未在真实Linux服务器执行训练，不能把依赖可安装或检查通过写成服务器任务已跑通。')
    table([['numpy','2.4.6'],['pandas','2.3.3'],['scipy','1.17.1'],['scikit-learn','1.9.0'],['xgboost-cpu','3.2.0'],['pyarrow','21.0.0'],['joblib','1.6.0'],['threadpoolctl','3.6.0'],['matplotlib','3.11.1']],['依赖','固定版本'])
    p('检查通过后运行下面的命令。workers表示并行计算多少只留出动物，默认4；示例使用8，请按服务器实际分配的CPU与内存调整。每个模型的计算线程限制为1，防止线程嵌套膨胀。可在你惯用的持久终端或调度作业内运行，日志写入任务目录。')
    code('''python "$TRIAL_TASK/run_linux.py" --workers 8 \\
  > "$TRIAL_TASK/run_linux.log" 2>&1

# After the log reports 49/49 complete:
python "$TRIAL_TASK/verify_results.py"
python "$TRIAL_TASK/make_figures.py"''')
    p('已有完整fold.json的动物会先检查文件完整性并跳过，余下37只按原编号续跑。只有progress.json而没有fold.json的目录不是完成的检查点，会从该动物的整轮计算重新开始。意外中断后可以再次运行同一命令；不要在另一个进程同时向同一输出目录运行第二份任务。')
    p('如果要让全部49只都在Linux重新计算，另解压一份独立副本，把该副本任务目录下的folds重命名为folds_from_mac以保留原件，再运行相同入口。没有完成检查点时会重算全部49只。若要改特征、参数或数据，应建立独立分析目录与新协议，不应把改变方法后产生的结果混入现有检查点。')
    p('核验程序会重新计算保存分数的排名、内层选型、分组隔离、来源与动物的权重，并从既有动物平均缓存独立重学模板作比对。全部通过后再生成六张英文学术图和完整逐株表。Kami排版还需要已安装的Kami技能与中文字体，可以把数值结果带回当前具备这些资源的机器完成。')
    p('固定数据、划分、种子和库版本保证续跑采用同一分析方案；CPU、操作系统和底层数值库的差别仍可能造成细小浮点差异，不能承诺跨平台逐位完全相同。manifest_mac.json保留本机来源，Linux执行历史另行记录。若XGBoost导入提示缺少libgomp.so.1，应补齐系统OpenMP运行库，而不是静默更换模型版本。')

    h('当前保存了什么，还不能得出什么')
    p(f'已完成并核验的是12只动物、{check["tested_trials"]:,}条测试trial，覆盖{check["tested_sources"]}个实际测试来源，共{check["predictions"]:,}条模型预测。每次预测仍有106个候选来源。它们按日期和动物顺序先完成，并非代表全部动物的随机子样本；另外37只的外层预测尚待Linux运行。')
    p('迁移包保存的检查点已经验证：每个完成的动物有52组预测，所有分数有限；保存的答案可以由分数重新得到；同动物从未跨训练与测试；内部候选选择可以从已保存的正确性矩阵复算。模板与输入哈希也已核对。原始数据没有修改，当前本机训练进程已停止。')
    p('单菌来源识别是检验解混的一项基础，但不是解混本身。真正的demix需要回答一份样本里有哪些成分、各占多少，以及混合后的神经响应是否还保留可辨认的信息。当前没有混合成分、比例或浓度的测试标签，Amplitude系数也不是菌株浓度，因此不能把纯菌分类或Top-5命中直接解释成已实现解混。')
    p('106个来源中100个只在一个日期出现，同一天只有11至13个来源。整动物留出时，同一天仍有其他动物进入训练，所以来源组成与实验背景的影响不能完全分离。完整分类比较结束后仍需保留这条边界；当前暂停状态更不能用少数日期的结果推断跨日期、跨培养批次或未知混合物的表现。')
    p('可运行入口为run_linux.py；核心实现为poster/src/poster_analysis/strain_trial_methods.py，其中load_trials在第77行、features在第115行、fit_trial_templates在第128行、metric_weights在第149行、run_fold在第298行。它调用现有strain_identification、strain_identification_optimization与preparation中的已冻结函数；完整源代码随迁移包保存。')
    p(f'归档文件为bacteria_trial_linux.tar.gz，文件大小约{bundle["bytes"]/1024/1024:.1f} MiB。BUNDLE_FILES.json逐文件记录SHA-256与大小，portable_contract.json记录必须保持一致的输入、代码、库版本和原始检查点哈希。验证失败时应先定位差异，不要仅为继续运行而跳过检查或改写哈希。')

    refs=['本项目冻结PROTOCOL.md、candidate_grid.json、split_plan.json与完整源代码；整理日期2026-11-07。',
          'scikit-learn官方文档：嵌套交叉验证、分类器比较、SVC、LDA与QDA、MLP和集成方法；查阅日期2026-11-07。',
          'XGBoost官方参数与安装说明；PyPI对应版本发布元数据；Linux依赖文件检查日期2026-11-07。',
          'Gemini 3.8 Flash的方法复核意见与独立权重核对已保存；原权重疑点在49个实际训练子集上复算一致，最大绝对差6.7e-16。']
    chapters=[]
    for kind,value in blocks:
        if kind=='h':chapters.append(dict(title=value,claim='',paragraphs=[]))
        elif kind=='p':
            if not chapters[-1]['claim']:chapters[-1]['claim']=value
            else:chapters[-1]['paragraphs'].append(value)
    contract=dict(type='long-doc',lang='cn',brief=dict(audience='实验研究者与在Linux复跑分析的合作者',
        job='理解三种输入与动物隔离的实现，并从保留检查点继续计算',template='long-doc',formats=['html','pdf'],
        length_target='约8至10页；完整说明参数与命令，以可读性为准',narrative='输入定义、特征、分组、方法、评分、Linux续跑、当前边界',
        required_facts=takeaways,required_assets=[],acceptance_checks=['Kami READY','所有命令与真实文件一致','不把部分结果说成完整比较',
        'HTML与PDF无导航或可点击跳转','逐页检查与320/1280像素浏览器检查','保留方法与验证范围'],
        preserve=['冻结科学代码与原始数据','12个完整检查点','动物隔离与三种输入的相同划分'],
        explicit_deviations=['用户要求文内零跳转，省略链接目录并关闭PDF书签。','真实输入示例使用Matplotlib绘制；正文中文、科学图与图注英文。',
          '提供实现代码片段与命令，代码属于可复现方法说明；不执行额外科学拟合。']),
        content=dict(title=TITLE,author='既有神经响应分析 · 方法与运行记录',date='2026-11-07',
          summary=dict(claim=lead,takeaways=takeaways),chapters=chapters,references=refs))
    (OUT/'linux_manual.content.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
    esc=html.escape
    body=['''<style>h1,h2,h3,h4,h5,h6 {bookmark-level:none;}
      figure img {display:block;width:100%;height:auto;} figcaption {text-align:left;}
      table {break-inside:auto;} tr {break-inside:avoid;} thead {display:table-header-group;}
      td,th,pre {overflow-wrap:anywhere;} pre {white-space:pre-wrap;word-break:normal;}
      .input-schema td:first-child,.input-schema th:first-child {white-space:nowrap;}
      @media print {.chapter {break-before:auto;margin-top:20pt;}}
      @media screen {.figure-scroll {overflow-x:auto;}.kami-table {min-width:620px;}.lesson p,.lesson li {overflow-wrap:anywhere;}}
      @media screen and (max-width:560px) {.figure-scroll img {min-width:640px;}.cover-title {font-size:32px;}.cover {min-height:auto;padding:24pt 0;}.cover-meta {margin-top:18pt;}}
      </style>''','<main class="lesson"><section class="cover"><div><div class="cover-eyebrow">既有神经响应分析 · 方法与运行记录</div>',
      f'<h1 class="cover-title">{TITLE}</h1><p class="lead">{esc(lead)}</p><ul>',
      *['<li>'+esc(t)+'</li>' for t in takeaways],'</ul></div><div class="cover-meta">既有神经响应分析 · 方法与运行记录<br>2026-11-07</div></section>',
      '<p class="screen-only hint">窄屏阅读时，图与表可以左右滚动；正文按顺序向下阅读。</p>']
    review=[TITLE,lead,*takeaways];opened=False
    for kind,value in blocks:
        if kind=='h':
            if opened:body.append('</section>')
            body.append('<section class="chapter"><h1>'+esc(value)+'</h1>');opened=True;review.append(value)
        elif kind=='p':body.append('<p>'+esc(value)+'</p>');review.append(value)
        elif kind=='code':body.append('<pre><code>'+esc(value)+'</code></pre>');review.append(value)
        elif kind=='table':
            classes='kami-table compact'
            if list(value.columns)==['对象','维度或定义','实现含义']:classes+=' input-schema'
            body.append('<div class="table-wrap">'+value.to_html(index=False,border=0,classes=classes,escape=True)+'</div>');review.append(value.to_string(index=False))
        elif kind=='figure':
            path=OUT/'figures/representation_example.png'
            with Image.open(path) as im:w,h=im.size
            body.append(f'<figure><div class="figure-scroll"><img src="{path}" width="{w}" height="{h}" alt="{esc(value)}"></div><figcaption>{esc(value)}</figcaption></figure>');review.append(value)
    body+=['<h2>资料与来源</h2><ul>',*['<li>'+esc(r)+'</li>' for r in refs],'</ul></section></main>']
    (OUT/'linux_manual.body.html').write_text('\n'.join(body))
    (OUT/'linux_manual_review.txt').write_text('\n\n'.join(review))


def render():
    subprocess.run([RUNTIME,str(skill_root/'skills/kami/scripts/build.py'),'--check-content',str(OUT/'linux_manual.content.json')],check=True)
    subprocess.run([RUNTIME,str(skill_root/'skills/learn-visually/scripts/build_lesson.py'),'--title',TITLE,
                    '--body',str(OUT/'linux_manual.body.html'),'--content',str(OUT/'linux_manual.content.json'),
                    '--out',str(OUT/'linux_manual.html'),'--force'],check=True)
    p=OUT/'linux_manual.html';document=p.read_text();image=OUT/'figures/representation_example.png'
    raw=image.read_bytes();document=document.replace(f'src="{image}"','src="data:image/png;base64,'+base64.b64encode(raw).decode()+'"');p.write_text(document)
    m=json.loads((OUT/'linux_manual.build.json').read_text());m['output_sha256']['html']=hashlib.sha256(document.encode()).hexdigest()
    m['image_packaging']=dict(method='Same PNG bytes embedded after Kami READY',sha256=hashlib.sha256(raw).hexdigest())
    (OUT/'linux_manual.build.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))


if __name__=='__main__':
    assemble()
    if '--assemble-only' not in sys.argv:render()
