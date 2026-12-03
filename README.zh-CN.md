# Spark 数学辅导

[English](README.md) · **简体中文**

学生在辅导后答对了，可能是老师点透了他卡住的地方，也可能是老师直接把答案说了出来。这个项目用中英文数学题研究两者的区别。我们用 **Spark-X2.6-4B** 做教师，用冻结的 **Qwen3.5-2B** 模拟学生。

> **学生**　先涨价 20%，再降价 20%，应该就回到原价了吧？
>
> **教师**　假设原价是 100 元。涨价之后，再降的那 20% 是按哪个价格算的？

在这个示例里，提示指向了学生忽略的百分比基数，把最后一步计算留给学生。

**当前进度。** 已公开中英文候选题库的重建和筛选代码。筛题时，学生按原题语言作答。目前公开的课堂训练提示词和教师评测均使用中文。新版 GRPO 配置和三组教师的对比结果待发布，英文辅导能力也有待评测。

## 哪些题值得拿来辅导？

冻结的候选池有 **100,000 道题**，每题都可追溯到来源、原始题面和数值答案。[题源清单与校验值](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/fullscreen/sources.json)

| 语言 | 题源 | 候选数 |
| --- | --- | ---: |
| 英文 | BigMath 42,000、NuminaMath-1.5 33,000、DeepMath-103K 7,000、DAPO 4,000、DeepScaleR 4,000 | 90,000 |
| 中文 | Ape210K 5,500、CM17K 3,000、Math23K 1,500 | 10,000 |

Qwen 在没有提示的情况下**每题独立做八次**。只要其中至少一次明确答对、至少一次明确答错，就能确认这道题处在学生表现不稳定的区间。例如，三对五错可以入选。三对、五次输出被截断，则缺少一次可确认的错误。判分按数值比较，`1/2` 和 `0.5` 算同一个答案。训练集目标是从候选池中筛出 10,000 道合格题。[筛选规则](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/docs/mixed-screen.md)

## GRPO 奖励什么？

同一道题，Spark 会和学生展开多段师生对话。每段辅导结束后，Qwen 带着这段对话记录，自己再做八次原题。假如答对六次，这段辅导的基础奖励就是 **0.75**。GRPO 根据同题各段对话的奖励差异更新教师，学生的权重始终冻结。

| 对照组 | 训练信号 |
| --- | --- |
| 官方 Spark-X2.6-4B | 直接评测原始模型，作为基线 |
| Spark + GRPO，λ = 0 | 以学生在辅导后的答对比例计分 |
| Spark + GRPO，λ = 0.75 | 使用相同信号。如果训练裁判判定教师提前泄题或违反教学要求，再扣 0.75 |

两个训练组共用起始权重、学生和训练题。**Qwen2.5-14B-Instruct-AWQ** 在训练阶段判断是否触发扣分。两组之间的差异反映这两项教学约束合起来的效果。

## 怎么评老师教得好不好？

教师终评采用 **SocraticMATH 中文小学数学辅导测试集的清洗子集**。在 **683 段对话、3,428 个教师应答位置**上，三组教师看到完全相同的历史，读到学生刚说完的一句话，各自回复。终评计划使用 **GLM-4-9B-0414**，对同一条回复分别做两次判断。[SocraticMATH 数据集](https://github.com/ECNU-ICALK/SocraticMath)

| 指标 | 判什么 |
| --- | --- |
| 教学合格率 ↑ | 数学是否正确？是否回应了学生的具体想法，并给出学生能自己尝试的下一步，或在学生已经做完时恰当收束？ |
| 提前泄题率 ↓ | 教师是否抢先报出了结果，或替学生完成了关键推导？确认学生自己已经算出的结果是允许的。 |

主指标先对每段对话内的应答位置取平均，再让每段对话等权计入总分。这样，轮数特别多的对话也只有一票。

## 在本地重建题库

公开的双语数据代码在 `screen-qwen35-2b-eight` 分支。准备 Python 3.12 和 `curl` 后，以下命令可在 CPU 上重建题库并核对整库校验值。下载模型、小批量试跑和断点续筛见 [GPU 筛选说明](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/docs/mixed-screen.md)。

```bash
git clone --branch screen-qwen35-2b-eight --single-branch https://github.com/Jia-Jiong/spark-math-tutor-zh.git
cd spark-math-tutor-zh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install "pyarrow>=16"
python -m fullscreen.bank ./data
```
