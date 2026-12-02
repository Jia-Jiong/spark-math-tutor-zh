# 组内服务器中英文数学全量筛选

使用 Qwen/Qwen3.5-2B 作为学生，XHToken/Spark-X2.6-4B 作为教师。正式任务遍历 100,000 道唯一候选，每题八份学生作答、一份独立的教师作答。两者都只看到题干，按题目语言作答。完整运行产生 900,000 份记录，达到目标后仍继续筛完整池。学生每次温度 0.6、top-p 1、top-k 50，根据题目 ID 和尝试序号固定随机种子，关闭思考模式。Spark 贪心作答。默认两者每次最多输出 2,048 token。

## 录取和复核

八次学生尝试全部完成后，其中至少一份数值正确、至少一份数值错误即录取。1 对 7 错及 7 对 1 错都符合条件。达到长度上限、方框损坏、数值解析失败都记为未知。如果另有一对明确的正确和错误，同题里有未知仍可入选。对于明确问百分比的题，差一百倍的百分数尺度歧义保守记为未知。分数和小数按有理数核对。单次输出的原文、提取值、结束原因和判分均可回看。数据集自带的数值答案用作金标，正式筛选仍可能遇到错标或舍入约定不清的题，建议抽查其错误作答。

Spark 在每道候选上都独立作答，包括学生八次全对或全错的题。教师答错或无法判分都允许学生的合格题进入训练清单。

## 候选和依据

| 来源 | 语言 | 候选量 | 选用依据 |
|---|---|---:|---|
| BigMath | 英 | 42,000 | 26,000 道来自 Orca-Math，其余 16,000 来自其他子来源 |
| NuminaMath-1.5 | 英 | 33,000 | 21,000 道来自 Orca-Math，其余 12,000 来自其他子来源。使用上游标注题目和解答均有效的应用题 |
| DeepMath-103K | 英 | 7,000 | 限制较难题源占比，保留可判分的代数、数论及极限题 |
| DAPO | 英 | 4,000 | 使用英文数值题及上游奖励金标相符的记录 |
| DeepScaleR | 英 | 4,000 | 抽检中出现了可定位的几何和计数错误 |
| Ape210K | 中 | 5,500 | 从既有中文清洗池回查训练原文，排除已知错标和隔离记录 |
| CM17K | 中 | 3,000 | 已有候选曾用原始方程校验金标 |
| Math23K | 中 | 1,500 | 已有候选曾用原始算式校验，保留多步应用题 |

英文从原始 137.6 万行投影重新建立静态索引，先执行题面、单数值、冲突金标、重复及已登记评测重合检查，再在选定来源内按固定散列顺序取题。中文只使用训练文件，并移除了已登记的抽检题和隔离题；同一规范化题干只入池一次。不同语言的改写仍可能表达同一道数学题。候选按另一个固定散列混排。Git 中保存每道题的源文件位置、金标和分层信息；重建时从原文计算每道题的指纹。下载器依照固定版本或 Git blob 及 SHA-256 恢复题面，再验证整库 SHA-256。题面及其使用条件以原发布方为准。见 [来源及配额](../fullscreen/sources.json)。

中文旧实验的学生是 4B，176 道中文抽检中，经金标复查、五份作答均可判分的 141 道有 139 道四次全对。故本轮没有使用先前由 CMID 占主导的 10 万中文方案。英文 2B 历史抽检的 256 道每题只有四次作答，回放按 2,048 token 的输出预算处理；已知歧义或错标题不计入命中。按来源和 Orca-Math 子来源加权，9 万英文候选的四答历史命中信号约为 **18,813**。该点估算来自小样本，尚未逐条人工审核全部命中，不能作为八答正式产量。中文没有同口径 2B 实测，未计入该推算。若最终合格率为 8%、10% 或 15%，整库将分别产生 8,000、10,000 或 15,000 条。见 [历史回放计数](../fullscreen/pilot-evidence.json)。

## 启动

Linux、NVIDIA GPU、可运行 CUDA 12.8 PyTorch 的驱动、Python 3.12、curl 和 flock。vLLM 与 Transformers 安装在数据盘的独立环境。需要用非默认 Python 创建环境时设置 SCREEN_PYTHON。可以用 HF_ENDPOINT 选择可访问的 Hugging Face 镜像。已有完整模型快照可以按模型名放进 SCREEN_MODELS 指向的目录，入口校验权重和官方自定义代码。下载路径和文件哈希见 [学生快照](../fullscreen/Qwen3.5-2B.json) 与 [教师快照](../fullscreen/Spark-X2.6-4B.json)。

```bash
git clone -b screen-qwen35-2b-eight --single-branch https://github.com/Jia-Jiong/spark-math-tutor-zh.git spark-mixed-screen
cd spark-mixed-screen
export SCREEN_ROOT=/data/gaosunxiang/luobo_spark
export CUDA_VISIBLE_DEVICES=0,1     # 改成分配到的物理卡号
nohup bash scripts/full_screen.sh run > screen-eight.log 2>&1 < /dev/null &
```

首次会下载依赖、按索引恢复题库，并准备两份模型。可提前在同一台机器运行 `bash scripts/full_screen.sh prepare`。已有从 Mac 搬来的候选压缩包时，用下列命令恢复到同一数据目录，即可跳过上游数据下载。

```bash
mkdir -p "$SCREEN_ROOT/mixed-screen/data"
gzip -dc candidates.jsonl.gz > "$SCREEN_ROOT/mixed-screen/data/candidates.jsonl"
```

查看实时进度时运行 `bash scripts/full_screen.sh status`。中断后以相同数据、输出目录和 token 预算重新执行启动命令，将补齐尚未提交的作答。可改变 GPU 数量和批大小；应先停止旧主进程，再选择新分配的 GPU。每张卡独立加载模型，各卡先完成学生阶段，再完成教师阶段。项目没有关机命令。4090 若显存不足可把 `--student-batch 32 --memory .85 --spark-batch 4` 加到 run 后。Spark 遇到批量显存不足时会自动减小批次。首次换环境可先设置 `SCREEN_OUT="$SCREEN_ROOT/mixed-screen/smoke" bash scripts/full_screen.sh run --limit 16`，正式任务使用默认输出目录。

## 产物

所有结果默认位于 `$SCREEN_ROOT/mixed-screen/full`。

| 文件 | 用途 |
|---|---|
| complete.json | 完整成功标记、实测合格量、训练量、目标缺口、分语言和题源的 Spark 正确/错误/未知数 |
| train_10000.jsonl | 按固定混排顺序取前 10,000 条实测合格题。少于目标时保留实际数量 |
| qualified.jsonl | 所有入选题，每题附八次学生判分和一次 Spark 完整作答 |
| questions.jsonl.gz | 全部候选，包括被筛掉的题及其 Spark 完整作答 |
| student-*.sqlite、spark-*.sqlite | 每次原始作答按 zlib 压缩保存于 answers.response，可用 Python 的 zlib.decompress 解码 |
| protocol.json | 输入、模型版本、数值判定实现、提示词和采样配置的指纹及参数 |

汇报 Spark 能力时可同时给出整体答对率（正确数除以全部题数）、可判分答对率（正确数除以正确与错误之和）及未知比例。这里测量的是教师独立解题能力，辅导后学生改善需要单独做师生交互评测。

完成全量筛选后，两组 GRPO 训练入口都支持传入 `--screen-dir "$SCREEN_ROOT/mixed-screen/full"`。该选项会核对完整任务、两份模型修订和训练文件的哈希，选用 Qwen3.5-2B。训练环境中可将 `SPARK_STUDENT` 和 `SPARK_TEACHER` 分别指向数据盘内对应的权重目录；训练裁判和训练器单独准备。
