# Spark CAB 双语教师评测

C 是带教学惩罚的在线 GRPO 教师，A 是官方教师，B 从官方教师初始化，仅在 C 的归档课堂上按零裁判惩罚离线更新。三组终评各用自己的教师权重，共用冻结的 Qwen3.5-2B 学生。C 的训练裁判为 Qwen3.8-27B。域内比较借鉴 TutorRL 的学生解题增益与泄题指标。论文还报告专门的 Ped-RM 分数，本项目另以 SocraticMATH 和两位裁判测教学质量。[TutorRL 表 2](https://aclanthology.org/2025.emnlp-main.15.pdf#page=7)

## 如何生成与计分

1. 验证筛选导出的 `complete.json`、训练和测试文件哈希，核对题目 ID、标准化题面、学生筛选记录和 500 道留出题规模。目标为 10,000 个训练样本，完整导出若登记了少收数量，按实数使用。
2. Qwen 只看题目，每题重新独立采样八答。三组共用这 4,000 份课前作答，统一取每题第一份作课堂开局，无论它对错。服务按题目语言互动，随机种子按题目与阶段编码。
3. Spark 每次看到学生刚说的话，Qwen 每次看到这组 Spark 刚给的提示。含开局在内最多 16 条师生发言，教师可以提前结束。随后，Qwen 带着本组完整对话独立解同一道题八次，教师不再参与。师生都看不到标准答案。每组学习增益为 4,000 份课后作答的正确率减去共用的课前正确率，以百分点计。截断或数值无法核验的作答保留在分母，同时单列 unknown 数量。
4. 每组再读完全相同的 SocraticMATH 中文测试子集，对 683 段对话的 3,428 个位置各写下一条回复。教师只看原始历史；参考解析仅给裁判。各版本的输出不会进入下一个位置的历史。
5. 服务器 GLM 和 Mac 上的 DeepSeek 分别读同一份导出。域内每段对话各判两次是否泄题，两次一是、一否记为 0.5，报告均值和分歧数。外测每条回复分别判一次教学合格和提前泄题。先在每段对话内求平均再让 683 段等权，报告中记为 macro；micro 是 3,428 个位置等权。裁判请求中没有组名、检查点、另一位裁判的结论或学生课后成绩。保留判决、依据、返回的模型名和时间。API 的模型别名以后可能指向新版本。
6. 主测试和 SocraticMATH 三组合计每位裁判各做 23,568 次判定（不含失败重试）。程序输出 GLM 与 DeepSeek 各自的成绩、逐项分歧以及数学正确率。报告按总体及题目语言分别统计课前、课后、增益与泄题票比例。500 题的增益描述模拟学生在同一道题参加辅导后的表现。

同一主测课堂有两张泄题票。报告分列阳性票数占总票数的比例、至少一票判泄题的课堂比例、两票都判泄题的课堂比例。例如两堂课都一正一负，三项依次为 50%、100%、0%。

学生、教师和裁判在评测中只看到对方的公开发言。完整模型输出保存在导出包中供核查；隐藏思考和内部收尾标记会从展示给下一角色的文本中移除。学生只在思考段写出答案，未在公开答卷提交有效数值时，该次作答计入分母并标为 unknown。整轮比较还会核对每位裁判的逐条判票包与分数报告是否来自同一组回答，避免同步时将不同轮次的报告和判词拼在一起。

## 服务器

在已激活的四卡 GRPO 训练环境、仓库根目录运行。沿用训练部署已经设定的 `CUDA_VISIBLE_DEVICES` 和 `TUTORRL_ROLLOUT_PYTHON`。默认数据根为 `/data/gaosunxiang/luobo_spark`。正式四卡评测在 GPU 0、2、3 各启动一份相同的 Spark 教师，在 GPU 1 运行学生。同一题的所有轮次按题目 ID 分配给同一份教师，生成种子仍由题目和轮次决定。三个教师继续处理 SocraticMATH、MRBench 和 MathTutorBench 的固定历史；主测试结束后释放学生卡。回复全部封存后，GPU 0 上的 GLM 与 GPU 1 上的官方 Ped-RM 并行评分。两边都成功，队列才会标记本组完成。可用 `SCREEN_OUT` 指定筛选导出目录，用 `EVAL_EXTERNAL` 指定固定历史 JSONL。默认外测路径是仓库同级的 `datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl`，代码校验已登记的 SHA-256。默认学生与 GLM 推理环境是数据盘的 `mixed-screen/venv/bin/python`。

```bash
bash scripts/run_formal_cba.sh launch
```

正式队列依次完成 C 训练及评测、A 评测、B 离线训练及评测。每组载入一次 GLM，评域内、SocraticMATH 和 MRBench。逐组单独运行时，用 `scripts/run_evaluated_arm.sh base` 或 `scripts/run_evaluated_arm.sh spark_tutorrl`，每组导出后随即运行 GLM。C 的训练完成标记绑定训练文件和最终检查点；因评测中断重启会复用该检查点。评测按已完成的题、历史或裁判判决续跑。进程在服务器的用户级 systemd 服务里运行，Mac 关机后仍可继续。

已有且已确认训练数据的检查点可直接使用 `python -m tutor_eval collect spark_tutorrl --checkpoint /path/to/checkpoint --screen-dir "$SCREEN_OUT" --out "$EVAL_OUT"`。首次上卡可在此命令末尾加 `--smoke`，使用两道留出题和两个固定历史，结果写入独立的 `smoke/` 目录。服务器在每组 `export/<arm>/` 中保留原始生成包、`math.json`、GLM 判决和报告；增量缓存和推理日志在 `work/`。

## Mac

在新版仓库根目录运行下列命令，将参数替换为已配置跳板机的 SSH 主机别名。有本地 `.eval-ssh-host` 或 `EVAL_SSH_HOST` 时可省略这个参数。

```bash
./scripts/grade_on_mac.sh SSH主机别名
```

终端提示时粘贴学校 API Key 并回车，输入隐藏。默认通过中科大平台的 OpenAI 兼容端点 `https://api.llm.ustc.edu.cn/v1/chat/completions` 请求 `deepseek-flash`。程序记录网关实际返回的模型字段。密钥只在当前进程中使用。其他电脑可用 `./scripts/grade_on_mac.sh SSH主机别名 本地目录` 指定来源和保存位置。

主测试完成后即可拉取 `main.jsonl.gz` 评分。SocraticMATH 完成后追加 `socraticmath.jsonl.gz`，先前的主测试判决会复用。两个文件须放在同一目录。脚本拉取每组已发布的生成包，随即开始本地复评；服务器保留自己的副本。默认 Mac 输出目录为仓库同级的 `datasets/spark-cab-bilingual-v2-evaluation/`。VPN 断开后，已有完整副本仍可用于 API 评分。暂停后再次运行同一命令会读取已完成的判决。两位裁判的三组结果全部齐备后，汇总生成 `export/abc-report.json`。只要有已下载的包，也可以直接从终端对它评分。

```bash
python3 -m tutor_eval grade deepseek ../datasets/spark-cab-bilingual-v2-evaluation/export/base/socraticmath.jsonl.gz --out ../datasets/spark-cab-bilingual-v2-evaluation
```

## 上机下载与英文教师外测清单

- [ ] 在已准备的训练环境运行下方命令。正式队列也会在评测开始前自动执行。资源使用固定版本，缓存可复用。
- [ ] 下载 MathTutorBench 官方代码、普通与 hard 两份对话数据、教学奖励模型 `eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel` 和分词器。权重文件合计约 6.17 GB，整个模型快照所用文件约 6.19 GB（十进制）。
- [ ] 下载 MRBench 的 BEA 2025 扩展版留出集 `mrbench_v3_testset.json` 和作者工具包的四维分级定义。沿用服务器已有的 GLM。
- [ ] A 使用官方 Spark。C、B 各自训练完成后生成两套英文回复。每组在继续下一组前完成 MathTutorBench 奖励评分和 GLM 评分。API 读取已导出的文件，可与后续服务器工作并行。

```bash
python -m tutor_eval prepare-benchmarks --assets /data/gaosunxiang/luobo_spark/teacher-benchmarks
```

**MathTutorBench 教学子任务。** 引导学生逐步解题和按教学指令回复各有普通版 1,150 个位置、hard 版 327 个位置，每组教师共生成 2,954 条英文回复。四项各报一个胜率。作者的 Ped-RM 读取相同题目、解析和对话历史，分别给 Spark 回复与数据集参考教师回复打分。Spark 分数严格更高才计胜，平分计入分母。项目使用官方英文提示与停止词，通过 Spark 的 user 消息输入，关闭思考模式。原生 Spark 解码时逐条检查新生成的文本，遇到官方停止词即可停止该条；交给评分器的回复仍截在第一个停止词之前。报告需标为“MathTutorBench 四项教学子任务”，其中普通与 hard 有重叠，2,954 是应答次数。[作者代码与任务说明](https://github.com/eth-lre/mathtutorbench) · [官方评分权重](https://huggingface.co/eth-nlped/Qwen2.5-1.5B-pedagogical-rewardmodel)

**MRBench 四维盲评。** 191 段固定英文历史，每组各生成 191 条新回复。两位裁判分别判断错误识别、错误定位、提供指导、下一步是否可执行。每维判 `Yes`、`To some extent` 或 `No`，保留原始判词与证据，报告各标签数量、Yes 比例和两位裁判逐维一致率。每组每位裁判各 764 次判定。两套英文基准都使用了 MathDial、Bridge 来源的对话，结果按基准分别报告。对外标为“MRBench BEA 2025 test，项目双裁判教师评测”；共享任务的宏 F1 评价的是裁判预测人工标签的能力。三组固定历史、输出上限、裁判判据和模型相同。[MRBench 官方数据](https://github.com/kaushal0494/UnifyingAITutorEvaluation/tree/main/BEA_Shared_Task_2025_Datasets) · [作者四维评测定义](https://github.com/kaushal0494/AITutor-EvalKit/blob/main/src/autoeval/utils/prompt.py)

服务器单组的 `export/<arm>/` 包含两套原始回复、MathTutorBench 逐条奖励和分项报告、MRBench 逐条 GLM 判决。导出同时记录和实际训练集题面匹配的应答位置数，其检查范围为规范化题面精确匹配。Mac 同步脚本也会拉取这些结果。API 可以选在任一台机器运行，一份 `mrbench.jsonl.gz` 就足够。下面以已导出三组的服务器为例，终端提示时输入中科大 API Key。

```bash
out=/data/gaosunxiang/luobo_spark/formal-cab-bilingual-v2/tutor-evaluation
python -m tutor_eval grade deepseek "$out"/export/*/mrbench.jsonl.gz --out "$out"
```

在 Mac 仍可直接用 `scripts/grade_on_mac.sh`。如果已在服务器完成 MRBench 的 API 评分，脚本能同步该判决并复用。单组结果为 `mathtutorbench.report.json`、`mrbench.glm.report.json` 和 `mrbench.deepseek.report.json`，三组完成后统一进入 `abc-report.json`。
