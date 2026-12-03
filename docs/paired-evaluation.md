# Spark 三组教师评测

A 是官方教师，B 是零教学惩罚的 GRPO，C 是带教学惩罚的 GRPO。三组使用冻结的 Qwen3.5-2B，统一在 B、C 的最终检查点测试。训练裁判仍为 Qwen2.5-14B-Instruct-AWQ。域内比较借鉴 TutorRL 的学生解题增益与泄题指标。论文还报告专门的 Ped-RM 分数，本项目另以 SocraticMATH 和两位裁判测教学质量。[TutorRL 表 2](https://aclanthology.org/2025.emnlp-main.15.pdf#page=7)

## 如何生成与计分

1. 验证筛选导出的 `complete.json`、训练和测试文件哈希，核对题目 ID、标准化题面、学生筛选记录和 500 道留出题规模。目标为 10,000 个训练样本，完整导出若登记了少收数量，按实数使用。
2. Qwen 只看题目，每题重新独立采样八答。三组共用这 4,000 份课前作答，统一取每题第一份作课堂开局，无论它对错。服务按题目语言互动，随机种子按题目与阶段编码。
3. Spark 每次看到学生刚说的话，Qwen 每次看到这组 Spark 刚给的提示。含开局在内最多 16 条师生发言，教师可以提前结束。随后，Qwen 带着本组完整对话独立解同一道题八次，教师不再参与。师生都看不到标准答案。每组学习增益为 4,000 份课后作答的正确率减去共用的课前正确率，以百分点计。截断或数值无法核验的作答保留在分母，同时单列 unknown 数量。
4. 每组再读完全相同的 SocraticMATH 中文测试子集，对 683 段对话的 3,428 个位置各写下一条回复。教师只看原始历史；参考解析仅给裁判。三个版本的输出不会进入下一个位置的历史。
5. 服务器 GLM 和 Mac 上的 DeepSeek 分别读同一份导出。域内每段对话各判两次是否泄题，两次一是、一否记为 0.5，报告均值和分歧数。外测每条回复分别判一次教学合格和提前泄题。先在每段对话内求平均再让 683 段等权，报告中记为 macro；micro 是 3,428 个位置等权。裁判请求中没有组名、检查点、另一位裁判的结论或学生课后成绩。保留判决、依据、返回的模型名和时间。API 的模型别名以后可能指向新版本。
6. 三组每位裁判各做 23,568 次判定（不含失败重试）。程序输出 GLM 与 DeepSeek 各自的成绩、逐项分歧以及数学正确率。500 题的增益描述模拟学生在同一道题参加辅导后的表现。

## 服务器

在已激活的四卡 GRPO 训练环境、仓库根目录运行。沿用训练部署已经设定的 `CUDA_VISIBLE_DEVICES` 和 `TUTORRL_ROLLOUT_PYTHON`。默认数据根为 `/data/gaosunxiang/luobo_spark`。评测先占用已分配卡列表中的前两张，分别加载 Spark 和 Qwen，主测试完成后释放学生卡。GLM 使用第一张卡。可用 `SCREEN_OUT` 指定筛选导出目录，用 `EVAL_EXTERNAL` 指定固定历史 JSONL。默认外测路径是仓库同级的 `datasets/tutorrl_zh_mixed_v2/socraticmath.scored.jsonl`，代码校验已登记的 SHA-256。默认学生与 GLM 推理环境是数据盘的 `mixed-screen/venv/bin/python`。

```bash
tmux new-session -d -s spark-abc 'bash scripts/run_evaluated_abc.sh > spark-abc.log 2>&1'
```

整套入口依次完成 A 的生成、B 的训练和生成、C 的训练和生成，最后统一加载一次 GLM。逐组单独运行时，用 `scripts/run_evaluated_arm.sh base`、`scripts/run_evaluated_arm.sh spark_grpo_zero` 或 `scripts/run_evaluated_arm.sh spark_tutorrl`，每组导出后随即运行 GLM。B、C 的训练完成标记绑定训练文件和最终检查点；因评测中断重启会复用该检查点。评测按已完成的题、历史或裁判判决续跑。进程在服务器的 tmux 会话里运行，Mac 关机后仍可继续。

已有且已确认训练数据的检查点可直接使用 `python -m tutor_eval collect spark_tutorrl --checkpoint /path/to/checkpoint --screen-dir "$SCREEN_OUT" --out "$EVAL_OUT"`。首次上卡可在此命令末尾加 `--smoke`，使用两道留出题和两个固定历史，结果写入独立的 `smoke/` 目录。服务器在每组 `export/<arm>/` 中保留原始生成包、`math.json`、GLM 判决和报告；增量缓存和推理日志在 `work/`。

## Mac

此 Mac 的 SSH 主机别名已由本地忽略文件 `.eval-ssh-host` 选定，沿用现有 SSH 跳板配置。在仓库根目录运行以下命令。

```bash
./scripts/grade_on_mac.sh
```

终端提示时粘贴学校 API Key 并回车，输入隐藏。默认通过中科大平台的 OpenAI 兼容端点 `https://api.llm.ustc.edu.cn/v1/chat/completions` 请求 `deepseek-flash`。程序记录网关实际返回的模型字段。密钥只在当前进程中使用。其他电脑可用 `./scripts/grade_on_mac.sh SSH主机别名 本地目录` 指定来源和保存位置。

主测试完成后即可拉取 `main.jsonl.gz` 评分。SocraticMATH 完成后追加 `socraticmath.jsonl.gz`，先前的主测试判决会复用。两个文件须放在同一目录。脚本拉取每组已发布的生成包，随即开始本地复评；服务器保留自己的副本。默认 Mac 输出目录为仓库同级的 `datasets/spark-tutor-evaluation/`。VPN 断开后，已有完整副本仍可用于 API 评分。暂停后再次运行同一命令会读取已完成的判决。两位裁判的三组结果全部齐备后，汇总生成 `export/abc-report.json`。只要有已下载的包，也可以直接从终端对它评分。

```bash
python3 -m tutor_eval grade deepseek ../datasets/spark-tutor-evaluation/export/base/socraticmath.jsonl.gz --out ../datasets/spark-tutor-evaluation
```
