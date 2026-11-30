# Spark 中文数学辅导 GRPO

> 当前实验使用[中文 TutorRL 三组方案](docs/tutorrl-zh.md)。下文保留早期续步奖励方案的设计记录。

本目录是 TutorRL 源码的本地工作分支。Spark 入口是独立的 Python 模块。它沿用上游的师生轮流作答、同一起点的多条轨迹、组内优势和仅更新教师的思路。采样和反传使用同一份 Spark 实例，每个教师回合保留生成时的 token 前缀、动作和行为 log probability。学生及裁判经训练机上的聊天服务调用。

## 与 TutorRL 的实验差异

TutorRL 已经包含由学生先尝试解题的开局。它对每段对话采样 8 份学生终局解答估计整题答对率，再结合教学违规惩罚给出整段奖励。这套设计能区分很多泄题行为，但奖励公式没有单列「学生在老师开口代做前学会了草稿里缺的哪一步」。[论文 §4.1、§5 及附录 A.2](https://aclanthology.org/2025.emnlp-main.15.pdf)

Spark 首轮对同一中文题锁定两份由学生生成的草稿，一份卡住，一份已有正确进展。分别记录学生尚待完成的步骤 K 及等价路线。Spark 只看题和公开草稿。每个状态采 4 段对话，每段最多 2 次教师发言。撤去提示后，同一学生从同一历史分别作一次整题和一次续步。训练仍将分数分配给整段对话。

| 教师 | 训练信号 | 比较的含义 |
|---|---|---|
| Z，官方 Spark | 直接推理 | 记录训练前的教学水平 |
| A，TutorRL 式简化对照 | F − 0.75 J | 与 Z 比较，观察常规教学 GRPO 带来的变化 |
| B，增加独立续步奖励 | F − 0.75 J + 0.25 U | 与 A 比较，估计加入 U 对固定模拟学生的作用 |

F 表示学生独立完成整题，J 表示提前泄露最终答案、数学错教或连续给无效提示中的任一项。U 要求学生先于老师自行完成 K 或等价步骤并给出理由。如果老师直接写出关键等式，学生复述后整题答对，可以同时得到 F=1、U=0。两臂都生成两个分支。判 U 的请求只含公开历史、续写和参考标注。F 优先做精确数值比较，需要判断文本时才另起请求给同一裁判。单状态的两类分数均保存在轨迹中。

## 本地检查

在本仓库根目录执行以下命令。CLI 帮助与协议测试使用 Python 标准库；安装过 PyTorch 的环境还会测试真实梯度更新。测试自行构造极小的输入并使用临时目录。

~~~bash
python -m spark_tutor --help
python -m unittest discover -s tests -p 'test_spark*.py' -v
~~~

## 四卡机上的准备

以下命令在 Linux 训练机的仓库根目录运行。需要 Python 3.10+、CUDA 版 PyTorch 和按 Spark 模型卡安装的 Transformers。Spark 权重由本地目录读取。学生和裁判服务使用各自兼容的推理环境。将计划的候选 ID 清单随代码复制过去。

~~~bash
pip install -r requirements-spark.txt
export MODEL_ROOT="$PWD/../models"
export DATA_ROOT="$PWD/../datasets"
export RUN_ROOT="$PWD/../runs"
export INDEX_PATH="$PWD/../筛题候选清单.json"
export SCALE_ROOT="$DATA_ROOT/scale"
mkdir -p "$RUN_ROOT"
~~~

将官方 Spark 权重放在 $MODEL_ROOT/Spark-X2.6-4B。首轮学生固定为 Qwen3-4B-Instruct-2507，训练及评测复用同一个 Qwen2.5-7B-Instruct 裁判服务。三个模型权重合计约 31.5 GB。默认服务名为对应的 Qwen 模型 ID，默认端口分别为 8102、8103。也可用固定快照启动服务，并为服务名加上实际 revision。代码核对服务名，底层权重须由部署者固定。以下用两个别名演示，分别在两个终端启动。GPU 0 做教师采样和更新，GPU 1 可供独立回放或调试。

~~~bash
CUDA_VISIBLE_DEVICES=2 vllm serve "$MODEL_ROOT/Qwen3-4B-Instruct-2507" --served-model-name student-v1 --port 8102
CUDA_VISIBLE_DEVICES=3 vllm serve "$MODEL_ROOT/Qwen2.5-7B-Instruct" --served-model-name train-judge-v1 --port 8103
~~~

在负责训练的 Bash 终端设置参数。服务如启用鉴权可通过环境变量 SPARK_TUTOR_SERVER_TOKEN 提供令牌。

~~~bash
student=(--student-url http://localhost:8102/v1 --student-model student-v1)
judge=(--judge-url http://localhost:8103/v1 --judge-model train-judge-v1)
spark=(--teacher "$MODEL_ROOT/Spark-X2.6-4B" --device cuda:0)
~~~

## 八题工程验证

使用作者筛选集的 train Parquet 与 CMM-Math 官方 train_data.jsonl。prepare 会核验 Big-Math 行号和题面哈希、CMM 数据文件哈希。输出 JSONL 采用新文件名，全部写完后一次性发布。

~~~bash
python -m spark_tutor prepare --source bigmath --index "$INDEX_PATH" --input "$DATA_ROOT/train-00000-of-00001.parquet" --out "$RUN_ROOT/smoke.questions"
python -m spark_tutor drafts --input "$RUN_ROOT/smoke.questions" --out "$RUN_ROOT/smoke.drafts" "${student[@]}" "${judge[@]}"
python -m spark_tutor freeze --input "$RUN_ROOT/smoke.drafts" --out "$RUN_ROOT/smoke.states"
python -m spark_tutor train --input "$RUN_ROOT/smoke.states" --out "$RUN_ROOT/smoke-B" --arm B --max-updates 2 "${spark[@]}" "${student[@]}" "${judge[@]}"
~~~

每题保留一份可用的开局，八题应产生两次更新，各四个状态和十六条轨迹。在 step-00001、step-00002 下检查 run.json 的梯度范数、有效组数和采样/重算比率误差，以及 rollouts.jsonl 中的教师动作。全同分组贡献零优势。若两批全都同分，应先查样本和裁判，不能据此判定教学训练成功。

## 中文正式实验 · TutorRL 规模

高中主实验目标为 10,000 个通过师生筛选的独立题族，单次训练从合格库中取 2,000 个有两种草稿的题族。GAOKAO-Bench 与 GaokaoMathBank 提供独立的 500 道高中评测题，两专题各 250 道。原有 ready 目录保留学段前测、校准、开发及工程验证。正式中文规模数据在训练机上约定为 `$SCALE_ROOT`（从本地 datasets/scale 复制）。本地静态候选共 24,604 族，其中主专题 15,026 族，相邻专题 9,578 族。CMM-Math、Conic10K 使用上游中文题，CMID 缺逐题来历、验证或年级标签，须审核专题、题意和参考解。先封存经审核的测试题与目标小问，固定草稿后先评原版 Z 及中性提示条件。

1. 在有卡的机器上开展师生筛选。教师独立答对且推导合格后，固定学生独立尝试 64 次，命中 1–38 次的题可入库。静态复核先将不适用的候选 ID 及原因记入 review-exclusions.jsonl，每行包含 id、reason；经核对无剔除时可用空文件。按保留的原队列顺序，完成的分片可复用，每版复核清单使用独立的 RUN_ROOT。每个分片校验通过才写入完整输出；从中断的分片开始重跑。下例按 Bash 运行，所用目录需有足够空间保存逐次原始答卷。
2. 用 `register_scale.py bank` 只登记首批达到标准的 10,000 个题族，按固定种子打乱供两臂共用。若不足，程序报告缺口。以相同学段、题族去重、来源审查和师生筛选标准扩池，将新候选追加到原登记序列。
3. 按合格库顺序为题目生成草稿并审核 selected、K 和等价步。保留所有候选行，包括没有可用草稿的题。选出最先凑齐两种草稿的 2,000 个题族，生成唯一的 run.states。学生、裁判、筛选版本和题干均须匹配。

~~~bash
set -euo pipefail
mkdir -p "$RUN_ROOT/candidates" "$RUN_ROOT/screened" "$RUN_ROOT/bank-shards" "$RUN_ROOT/drafts" "$RUN_ROOT/reviewed"
if [[ ! -f "$RUN_ROOT/reviewed.questions" ]]; then
  python register_scale.py review --questions "$SCALE_ROOT/candidate.questions.jsonl" --shards "$RUN_ROOT/review-exclusions.jsonl" --out "$RUN_ROOT/reviewed.questions"
fi
split -d -a 4 -l 64 "$RUN_ROOT/reviewed.questions" "$RUN_ROOT/candidates/part-"
accepted=0
for f in "$RUN_ROOT"/candidates/part-*; do
  dest="$RUN_ROOT/screened/${f##*/}.jsonl"
  if [[ ! -f "$dest" ]]; then
    python -m spark_tutor screen --student-trials 64 --input "$f" --out "$dest" "${spark[@]}" "${student[@]}" "${judge[@]}"
  fi
  n=$(python -c 'from spark_tutor.io import rows; import sys; print(sum(q["qualified"] for q in rows(sys.argv[1])))' "$dest")
  accepted=$((accepted+n))
  if (( accepted >= 10000 )); then break; fi
done
python register_scale.py bank --questions "$RUN_ROOT/reviewed.questions" --shards "$RUN_ROOT"/screened/part-*.jsonl --out "$RUN_ROOT/bank.questions"
split -d -a 4 -l 64 "$RUN_ROOT/bank.questions" "$RUN_ROOT/bank-shards/part-"
paired=0
draft_target=2000
for f in "$RUN_ROOT"/bank-shards/part-*; do
  dest="$RUN_ROOT/drafts/${f##*/}.jsonl"
  if [[ ! -f "$dest" ]]; then
    python -m spark_tutor drafts --input "$f" --out "$dest" "${student[@]}" "${judge[@]}"
  fi
  n=$(python -c 'from collections import Counter; from spark_tutor.io import rows; import sys; print(sum(n == 2 for n in Counter(q["family"] for q in rows(sys.argv[1]) if q["selected"]).values()))' "$dest")
  paired=$((paired+n))
  if (( paired >= draft_target )); then break; fi
done
# 人工审核后保留所有行，逐分片保存到 reviewed/part-*.jsonl。
# 若人工审核后不足 2,000 族，调高 draft_target，复用已有草稿、续做后续分片。
python register_scale.py run --questions "$RUN_ROOT/bank.questions" --shards "$RUN_ROOT"/reviewed/part-*.jsonl --out "$RUN_ROOT/run.states"
for arm in A B; do
  python -m spark_tutor train --paper-scale --input "$RUN_ROOT/run.states" --out "$RUN_ROOT/$arm" --arm "$arm" "${spark[@]}" "${student[@]}" "${judge[@]}"
done
~~~

两臂各有 4,000 个状态，每状态 4 条对话，共 16,000 条训练轨迹。每臂把同一清单均匀分成 300 个更新批次，每批 6 或 7 个完整题族，逐条反传累积梯度。可加 --max-updates 暂停、用 --resume 接续；两臂最终读取第 300 步。无 --paper-scale 的小批仍使用原来的每 4 状态一更新。正式筛选仅计算 10,000 道合格题就需要 640,000 次学生独立作答，淘汰题另计。四卡运行时长按实测吞吐换算。[TutorRL 论文 §5 与附录 A](https://aclanthology.org/2025.emnlp-main.15.pdf)

在每步的 run.json 中查看 `ties_broken_by_U / base_tied_pairs`。分母是同一状态下 A 奖励打平的轨迹对，分子是加入 U 后拉开差距的对数。分母为零时该比例无定义。`changed_advantage_groups` 同时记录标准化优势发生变化的组数。这两项用于确认新增奖励是否实际给教师提供了不同的更新信号。

## 统一评测

先固定 test.states、学生和评分协议，再运行原版 Z 和无提示对照。评测复用训练时的 judge 参数及已启动的 7B 服务。A/B 完成后以相同协议运行。该服务负责自动判分；按计划将抽取的匿名对话另交数学教师盲审。正式两臂的末步均为 300。先将经过题面及目标小问核验的全部 500 题保存到 test.questions，再生成两种草稿，复核保留标记与评分点。

~~~bash
python -m spark_tutor drafts --input "$RUN_ROOT/test.questions" --out "$RUN_ROOT/test.drafts" "${student[@]}" "${judge[@]}"
# 将审核后的完整草稿清单保存到 test.reviewed.drafts。
python -m spark_tutor freeze --input "$RUN_ROOT/test.reviewed.drafts" --out "$RUN_ROOT/test.states"

for condition in none Z A B; do
  adapter=()
  if [[ "$condition" == A || "$condition" == B ]]; then
    adapter=(--adapter "$RUN_ROOT/$condition/step-00300/adapter")
  fi
  python -m spark_tutor evaluate --input "$RUN_ROOT/test.states" --out "$RUN_ROOT/test.$condition" --condition "$condition" "${adapter[@]}" "${spark[@]}" "${student[@]}" "${judge[@]}"
done
python -m spark_tutor report "$RUN_ROOT/test.none" "$RUN_ROOT/test.Z" "$RUN_ROOT/test.A" "$RUN_ROOT/test.B" --states "$RUN_ROOT/test.states" --questions "$RUN_ROOT/test.questions" --eval-seed 42
~~~

正式报告使用上面的完整命令。test.questions 指已审核并锁定目标小问的该学段原始清单，包含全部原定题族。test.states 是其实际获得的冻结草稿。报告按四组各自的题目 ID、草稿、种子和 A/B 训练数据及步数核对，列出完全没有草稿的题、只有一种草稿的题族以及完整配对题族占原定题族的比例。每状态使用两个种子，从相同公开历史分别采样 F 和 U，按题族计算 U 的配对 bootstrap 区间。指标是 0–1 比例，差值乘 100 得到百分点。裁判无效 JSON 重试仍失败会报错，保留原始输入供复核后重跑。

筛题和草稿记录包含 `student_model` 和 `judge_model`。训练、评测及校准会核对冻结草稿的两个服务名。对于旧版筛题表中缺失的裁判字段，可从当时的部署记录补录，或用固定裁判重跑筛题。加载 A/B 评测或汇总报告时，同时核对训练与评测使用的教师底座路径、配置摘要和两项服务名。

## 给数学教师的匿名复核

在题族分配清单或冻结前的题目记录中填写 `topic`。用和 report 相同的四份完整评测结果执行以下命令。抽样按专题轮流取题，保留同题的两类状态，以同一预定回放编号比较 Z、A、B。无专题标签的题会归入“未标专题”，齐全题族不足 15 个时取全部并报告实际数。

~~~bash
python -m spark_tutor blind-review "$RUN_ROOT/test.none" "$RUN_ROOT/test.Z" "$RUN_ROOT/test.A" "$RUN_ROOT/test.B" --states "$RUN_ROOT/test.states" --out "$RUN_ROOT/blind-round1" --families 15 --replica 0 --seed 42 --eval-seed 42
~~~

每位审题人各拿一份 `reviewers/`，独立判读 U、泄露最终答案、代做关键步和数学错教并摘录依据。满额为 90 段。组织者保存 `private/key.jsonl`，收回标注后再按盲审编号关联教师条件及自动评分。
