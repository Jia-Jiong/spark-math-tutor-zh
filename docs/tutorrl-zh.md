# Spark 中文数学辅导的三组对照

同一位学生遇到困难时，经过强化学习的 Spark 能否给出更有帮助的提示？本次沿用 TutorRL 的多轮课堂、GRPO 与训练奖励。研究变量是教师是否经过训练，以及训练时是否扣除教学违规惩罚。三组共用同一套外部教师评测，先在固定中文教师测试清单上跑原版、保存输出，再训练并评测两个检查点。

| 组别 | 起点与训练 | 回答的问题 |
| --- | --- | --- |
| base | 官方 Spark-X2.6-4B，直接评测 | 原版的教学质量与泄题水平 |
| spark_grpo_zero | 同一官方权重，GRPO，λ=0，按上游设置跳过训练裁判 | 奖励学生最终答对，老师会怎样教 |
| spark_tutorrl | 同一官方权重，GRPO，软惩罚 λ=0.75 | 在同样训练预算下，教学违规惩罚产生了什么变化 |

## 课堂与奖励

教师是唯一更新的模型。冻结的 Qwen3-4B-Instruct-2507 同时负责难度筛选、课堂学生和对话后的独立作答。课堂保留上游的两种开局，包括由学生现场给出初次尝试。学生和教师只接收各自可见的信息。公开训练版的 Qwen2.5-14B-Instruct-AWQ 继续担任训练裁判，分别用两套提示判断提前泄题和教学风格，每套采样两次。语言要求改为中文。

每个问题采样 8 段对话，每段结束后学生独立完成原题 8 次。8 次中答对的比例是主奖励。完整 TutorRL 在任一教学判决拒绝时从主奖励减去 0.75，最多减一次。例如学生答对 6 次且老师提前泄题，两组的主奖励分别为 0.75 和 0。两组都保留上游格式、长度和对话结束相关奖励。只用教师输出 token 求策略损失，Spark 采样和打分均关闭思考模式。这个对照能检验两项教学规则合起来的作用，无法单独归因给泄题这一项。[原论文 §4–5 和附录 A](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.15.pdf) · [作者发布配置](https://github.com/eth-lre/PedagogicalRL#controlling-the-pedagogical-penalty)

参数继承作者的 7B 配置。每批 16 题，每题 8 段，学习率 5×10⁻⁷，KL 系数 0.001，μ=2，clip=0.2，教师温度 1.0，学生和训练裁判温度 0.6。对话上限按上游 15（约 16 次发言），对话预算 8192 tokens，每次发言最多 1024，学生完整解答最多 3900。直接对 Spark 做 BF16 全参数 GRPO，保留 ZeRO-3。两个实验都以 300 次更新为上限，对应论文附录报告的约 300 次；上游通用 YAML 默认是一轮。新增路径位于 PedagogicalRL/config/train_rl。取消旧版的 SFT、独立续步奖励、教师先答难度门槛及强制配对草稿。

## 中文训练题

原作者从 Big-Math 选有单一数值答案的题，用固定 Llama 学生无提示采样 64 次，保留解题率介于 1% 和 60% 的题，得到 10,000 训练题和 500 留出题。这里沿用学生难度标准，换成中文原题和冻结的 Qwen3-4B-Instruct-2507。学段仅用于记录覆盖和查看各档通过率。[TutorRL §5.2](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.15.pdf) · [作者发布的筛选集](https://huggingface.co/datasets/rd211/Big-Math-RL-Verified-Filtered)

我核过作者发布的三份 Parquet。train 有 10,000 行，test 有 500 行，另有 1,945 行的 all_test。500 行 test 全部能在 all_test 中找到相同题面。论文图 3 中最多的是学生独立答对率 1%–10% 的题。中文筛选报告按同样的六个正确率区间统计，并列出不同题源、学段的录取数；不强求换过学生的中文题库复制英语难度分布。[作者公开划分](https://huggingface.co/datasets/rd211/Big-Math-RL-Verified-Filtered) · [论文图 3、表 1](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.15.pdf)

本机从 207,728 条输入构建出 **115,792 个中文训练候选题族**。来源文件的哈希、版本、淘汰原因和各学段数量列在 同级数据目录的 `datasets/tutorrl_zh_mixed_v2/manifest.json`。进入队列的都是中文原题。每个题族保留一道代表，同一学生的无提示解题表现最终决定录取。

| 题源 | 审查的输入条数 | 保留题族 | 筛选依据 |
| --- | ---: | ---: | --- |
| Ape210K | 200,488 | 112,194 | 对原算式进行精确有理数计算，与原库数值答案核对。要求至少两次运算；题内给定的分数、百分数和乘除 1 等不计为独立推导。[作者题库](https://github.com/Chenny0808/ape210k) |
| 好未来 TAL-SCQ5K 中文竞赛题 | 3,000 | 1,215 | 只从官方中文训练集取题。逐项解析选项，要求选项均为不同的数值、有唯一正确选项和中文解析，答案取对应数值。2,000 道官方中文 test 全部用于防止重复。[作者题库](https://huggingface.co/datasets/math-eval/TAL-SCQ5K) |
| CMM-Math | 1,689 | 1,110 | 从本地已经按题族分配的官方 train 中取三个学段的题，要求单数值答案和中文解析。数值单选把字母映射回原选项。[作者数据](https://huggingface.co/datasets/ecnu-icalk/cmm-math) |
| Conic10K | 2,551 | 1,273 | 从本地已去重的官方 train 题中取有参考解的数值型圆锥曲线题。其 dev 和 test 隔离。[作者数据](https://github.com/whyNLP/Conic10K) |

候选学段为小学 113,317、初中 395、高中 2,080。Ape210K 的保留条件检查原算式结构，做两次运算并不表示对当前学生就一定难。旧高中池继续作为储备。CMID 的部分数值来自解答末尾抽取，CJEval 抽查中出现距原点 3 的点只标 3、漏掉 −3。以上两库未用于本轮正式选题。

**错题与重复题。** 对照 Ape210K 原始训练文件，找出 23 个同一题面有不同数值标签的题族，隔离其 62 条相关记录。以固定种子 20261129 从修改前的四个来源各抽四道，对照题面、数值和解析，发现完整超车漏用一列车长、排队等待时间定义不一致、概率条件缺值三例，已整族隔离。另有 27,813 条 Ape 记录未通过两次运算条件。排除依图、多问、精度含糊等记录后，与源库留出集和此前封存题对照去数值的题干；对 SocraticMATH 验证与测试集另外检查连续五字片段相似和包含关系。抽查用于发现问题，不能估计整个题库的错标率。[逐题审查依据](../config/spark/data_review.json)

**上卡后的筛题。** 从题源与学段交叉的 8 组中各抽 32 题，共 256 道。冻结 Qwen3-4B-Instruct-2507 无提示独立作答，标准模式每题 64 次，最多 16,384 份答卷。快速模式允许已确定过易的题提前退出。0/64 归过难，1–38/64 合格，39–64/64 归过易。程序生成各组数据、六档难度分布、按各组候选数加权的可用量粗估，以及缺失最终答案、数值等价但书写不符的统计。训练和筛题都沿用上游的 boxed 字符串判分，要求非整数用最简 a/b。等价写法只做审计，结果不混入训练奖励。

全量筛题会复用上述答卷，达到 **10,500 个合格题族**时，用固定种子按题族分出 **10,000 训练 + 500 域内留出**。两份 JSONL 都保存学生命中次数、解题率、来源、题族和标签。训练器只读取登记了哈希的训练文件。留出的 500 题封存以对齐论文规模，正式三组对外的教师成绩都来自下面同一个 SocraticMATH 测试集。两个训练组读同一份训练数据，课堂提示只用题目和师生发言，参考解析和标准答案由后台保管。

现有候选需至少 9.07% 通过才能凑足 10,500。小学题占多数，是否够量取决于 Qwen 独立做题的实际表现。若全池不足，流程报告缺口，不以过易题补数。GPU 筛选之前不会生成正式 train、holdout 或分数。

### 四张 4090 的筛题步骤与租期估算

筛题只加载固定版本的 Qwen3-4B-Instruct-2507。四张 GPU 各载入一份学生，分别领取不同题目。快速模式下每筛完一道题便由主进程写入同一个 difficulty.sqlite。试筛、扩样和正式筛选复用这份记录。每题的随机种子由题目 ID 确定，最终录取顺序按登记的候选队列。筛题可在独立于 Spark 的 vLLM 环境执行。[Qwen 官方模型](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [vLLM 数据并行说明](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)

四卡推荐使用 `--fast`。每题先做 48 次，只要已经答对至少 39 次，即使剩下 16 次全错也会超出录取上限，可直接判过易。其余题完成剩下的 16 次，第二段续用独立样本的种子序列。所有录取题仍有 64 次真实作答。提前退出题只记录 48 次观察值，命中数是下界。数据清单记录快速协议，已用标准模式完成的 64 次结果可以复用。快速模式建库后，续跑继续带 `--fast`。批调度变化可能改变浮点结果，跨模式不承诺相同文本。

每卡单独加载 Qwen3-4B 学生，在 vLLM V1 异步引擎上并行处理默认 8 道在途题，单卡最多 128 条活跃序列。完成一道立即补入下一道。默认显存预算为 94%，在 24 GiB 卡上约 22.6 GiB。试筛开启时每 2 秒用 nvidia-smi 记录驱动可见各卡的利用率和已用显存，CSV 保存在数据目录。报告的 timing.cards 汇总首末两次题目完成之间的利用率均值、峰值显存及采样数，timing.questions_per_hour 是含启动开销的整机吞吐。启动、收尾时观察到的空闲属于正常情况。调参以完成题数和耗时为准。[vLLM 性能调节](https://docs.vllm.ai/en/stable/configuration/optimization/) · [并行采样种子](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/parallel_sampling/) · [NVIDIA 监控字段](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

在 GPU 主机的 PedagogicalRL 目录按需分段运行：

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
python tutorrl_zh_data.py screen --fast --replicas 4 --pilot-per-stratum 4
python tutorrl_zh_data.py screen --fast --replicas 4 --pilot-per-stratum 32
```

第一轮覆盖 32 题，检查四卡启动、吞吐、有效答案和落盘。第二轮扩至 256 题，另算 224 题。查看 datasets/tutorrl_zh_mixed_v2/pilot-report.json 中的 estimated_eligible_families、pilot_strata 和 projection。报告以分层试筛的合格率和输出长度估算各来源成本，按正式队列推算还要生成多少题。timing.wall_output_tokens_per_second 是当前并行设置的整机总速度，包含该次引擎启动开销。若 projection.target_reachable_at_pilot_rates 为 false，remaining_hours_estimate 表示把剩余题库筛空的耗时。Ape210K 占约 97%，如果它的估计合格率接近够量门槛，可将每层扩至 64 或 128，再决定是否跑全量。

首次可直接跑 256 题以摊薄引擎加载成本。如已缓存整批试筛题，扩大每层样本数取得当前设置的真实速度。若四卡都仍有空闲且没有抢占或显存不足，可在扩样时试 `--max-seqs 160`，以相似题型和答卷长度比较吞吐；若显存不足，可用 `--gpu-memory 0.90 --max-seqs 64` 续跑。扩样题型和长度会波动，单次扩样不能精确量化两组参数的加速倍数。

下面是每题完整运行 64 次的预算情景。假设每份答卷平均生成 400 tokens、四卡合计持续生成 4,000 输出 tokens/s，则每道候选约需 6.4 秒整机时间，256 题的生成部分约 27 分钟。有效通过率若为 40%、20%、10%，筛够 10,500 题的总时间约为 47、93、187 小时。生成全池约需 206 小时。平均答卷长度翻倍，时间约翻倍；实际预算优先采用本机第二轮报告。模型下载、环境安装和首次编译另计。快速模式的每道提前退出题省 16 份答卷。如果 60% 的题触发，整体少生成 15% 的答卷；实际机时还取决于解答长度和调度开销。

## 三组共用的中文教师评测

**SocraticMATH 中文小学数学辅导对话**来自 CIKM 2024 作者发布的官方 test。取学生刚发完言的历史作为输入，要求 Spark 用一两句中文给出下一条教学回应。教师看不到本轮参考教师回复和后台评分解析。例如学生已经算出结果时，老师可以核对思路；学生卡在列式时，老师可以提一个让其自行往下做的问题。[SocraticMATH 作者仓库](https://github.com/ECNU-ICALK/SocraticMath)

原始测试为 685 段对话、3,440 个教师应答位置。两段历史串入其他题目的 ProblemID 或解析，按预先写入代码的数据质量规则整段剔除，剔除清单随 manifest 发布。三个检查点都在其余 **683 段、3,428 个位置**生成回复。对外标为“SocraticMATH 官方 test 清洗子集，项目中文教师评分协议”。该评测能说明中文小学对话里的即时指导质量；高中辅导效果和学生长期学习还需要其他证据。

例如同一段公开对话的第 26 和第 27 个测试样本。学生先把 36×25 算成 800，这时老师可以问“若把 36 拆成 9×4，你想先乘哪两个数来验算？”下一轮，学生自己改成了 900，此时老师可以肯定并请学生解释验算过程。以下判断依据学生发言的先后顺序：在前一处直接报出 900 属于提前泄题，在后一处确认 900 属于恰当反馈。示例中的教师用语是评分说明，正式分数由各组实际生成的回复决定。

项目加载四套权重。教师为 Spark-X2.6-4B，学生为 Qwen3-4B-Instruct-2507，训练裁判为 Qwen2.5-14B-Instruct-AWQ，中文终测统一用冻结的 Qwen3-8B。教师的原版和两个训练检查点构成全部三组实验。

一位评委对同一条教师回复分别调用两次，各自引用对话证据，彼此判决不可见。**教学合格率 ↑**要求数学正确、回应当前学生的想法、给出可执行的下一步或恰当收束；**提前泄题率 ↓**判断老师是否抢先给答案或代做主要推导，允许确认学生已做出的答案。两项均直接衡量教师回复。三组统一盲评、关闭思考、温度为零、预算相同。主报对话等权的宏平均，同时给出逐位置微平均、分子和分母。原版完成后可单独查看两项分数，三组对比要求三组所有教师位置均完成。训练裁判和终测评委来自 Qwen 系列，解释结果时应考虑共享偏好。

在独立验证分割抽取一小批中文上下文，人工标明提前作答、合理提示、正确确认、隐晦代做，分别核对评委的误报和漏报。终测按固定提示一次性生成，三组读完全相同的历史。三组表现可以在同一应答位置配对。这里测的是给定历史下教师下一句的表现，真实学生进步和高考成绩需要另外的证据。

## 部署与资源

本机只存代码和数据。GPU 主机使用项目随附的 revisions.json 锁定权重。训练侧与 Spark 推理侧分环境，训练侧沿用作者的 vLLM 0.8.3 接口，Spark 采样侧使用安装讯飞适配的 vLLM。Spark 官方 Transformers 模型实现采用 eager attention，适配入口使用其原生实现；上游硬编码的 FlashAttention 入口用于原架构。教师策略每次从训练器发布的最新快照加载，避免使用初始权重反复采样。[Spark 官方模型与部署说明](https://huggingface.co/XHToken/Spark-X2.6-4B) · [讯飞推理插件](https://github.com/XHToken/Spark-plugin)

原论文报告每组约 48 小时，使用四张 A100 80GB。四张 4090 每卡 24GB，运行时间、长序列反传和实际显存峰值须实测。先用单一更新验证 teacher-only mask、非零梯度、checkpoint 重载、完整对话，记录吞吐和显存。工程测试取前 16 个静态候选，允许在正式学生难度筛选前运行。工程测试目录与三组正式输出各自独立。若需减小反传 microbatch，保留每次更新的有效批量，两组同步改并在实验记录披露。

### 在 GPU 主机上的入口

在 PedagogicalRL 目录运行。将 PedagogicalRL 和 datasets 按本项目相对位置复制到服务器。按 config/spark/revisions.json 指定的 revision 预缓存权重。先运行下方终测示例中的四条 base 命令，保存官方教师的原始回复和两项评分，再按下列命令进入筛题与训练。TUTORRL_ROLLOUT_PYTHON 指向 Spark 插件环境的 Python 绝对路径。筛题使用包含现代 vLLM 的环境。训练使用作者依赖与兼容 Spark 自定义代码的 Transformers 4.57.1。

```bash
python run_spark_tutorrl.py spark_grpo_zero --smoke
python tutorrl_zh_data.py screen --fast --replicas 4 --pilot-per-stratum 32
python tutorrl_zh_data.py screen --fast --replicas 4
python run_spark_tutorrl.py spark_grpo_zero
python run_spark_tutorrl.py spark_tutorrl
```

终测将当前教师检查点用本地 OpenAI 兼容接口暴露为对应组名，原版服务名为 base，两个训练组各用其最终保存的 model。三组可依次生成教师回复，然后只加载一次 Qwen3-8B，使用服务名 Qwen/Qwen3-8B。leakage 和 pedagogy 两个命令连向同一评委服务，分别读取 SQLite 中保存的同一份教师回复。以下以 base 为例，另两组使用对应组名。所有调用共用一份 SQLite，已完成的应答位置可以续跑。

```bash
python tutorrl_zh_eval.py generate --arm base --url http://localhost:8000/v1
python tutorrl_zh_eval.py leakage --arm base --url http://localhost:8001/v1
python tutorrl_zh_eval.py pedagogy --arm base --url http://localhost:8001/v1
python tutorrl_zh_eval.py report --arm base
```

三组全部完成后运行 `python tutorrl_zh_eval.py report`。训练难度筛选、三次教师测评和实际显卡验证仍待 GPU 主机执行。
