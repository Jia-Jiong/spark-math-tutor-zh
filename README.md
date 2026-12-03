# Spark Math Tutor

**English** · [简体中文](README.zh-CN.md)

A student can get the right answer after a lesson because the tutor gave a good hint, or because the tutor gave away the answer. This project uses Chinese and English math problems to study that distinction. We train **Spark-X2.6-4B** as the tutor and use a frozen **Qwen3.5-2B** as the student.

> **Student** 　A price goes up by 20% and then down by 20%. I think it ends up where it started.
>
> **Tutor** 　Try a starting price of 100. After the increase, which price do you take 20% off?

In this illustrative exchange, the hint identifies the student's mistake about the percentage base. The student still has the final calculation to do.

**Project status.** The bilingual candidate pool and its reproducible screening pipeline are available. Screening uses prompts in each problem's language. The published classroom training prompts and the current tutor benchmark use Chinese. The updated GRPO configuration and the three-way comparison are pending public release. English tutoring performance has yet to be evaluated.

## Which problems make useful lessons?

The frozen pool contains **100,000 candidate problems** with numeric answer keys. Each question retains its source, original text and answer. [Source manifest and checksums](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/fullscreen/sources.json)

| Language | Sources | Candidates |
| --- | --- | ---: |
| English | BigMath (42,000), NuminaMath-1.5 (33,000), DeepMath-103K (7,000), DAPO (4,000), DeepScaleR (4,000) | 90,000 |
| Chinese | Ape210K (5,500), CM17K (3,000), Math23K (1,500) | 10,000 |

Qwen attempts each problem **eight times without a hint**. A problem qualifies when at least one attempt is verifiably correct and at least one is verifiably wrong. For example, three correct answers and five wrong ones qualify. Three correct answers and five truncated responses leave the difficulty unresolved. Fractions and decimals are compared by numeric value. The target is 10,000 qualified training problems. [Screening protocol](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/docs/mixed-screen.md)

## What does GRPO reward?

For the same problem, Spark tutors the student through several sampled conversations. After each conversation, Qwen keeps the dialogue history and attempts the original problem independently eight times. Six correct attempts give that conversation a base reward of **0.75**. Group Relative Policy Optimization (GRPO) uses differences in reward across conversations to update the tutor. The student stays frozen.

| Tutor under comparison | Training signal |
| --- | --- |
| Official Spark-X2.6-4B | Unmodified checkpoint, evaluated as the baseline |
| Spark + GRPO, λ = 0 | Rewards the student's post-dialogue answer accuracy |
| Spark + GRPO, λ = 0.75 | Uses the same signal and deducts 0.75 if the training judge flags an early answer reveal or a failure to follow the tutoring criteria |

The two training arms share the starting checkpoint, student and training problems. **Qwen2.5-14B-Instruct-AWQ** judges the teaching constraints during training. Comparing the two arms measures the joint effect of those constraints.

## How is the tutor evaluated?

On the cleaned Chinese elementary-math test set from **SocraticMATH**, all three tutors see the same **3,428 points in 683 dialogues**. At each point, the history ends with a student's turn. Each tutor writes the next reply. The planned final judge, **GLM-4-9B-0414**, scores each reply on two criteria in separate calls. [SocraticMATH dataset](https://github.com/ECNU-ICALK/SocraticMath)

| Metric | What the judge checks |
| --- | --- |
| Teaching quality pass rate ↑ | Is the math sound? Does the reply address the student's reasoning and give them a step they can try, or confirm a solution they have finished? |
| Premature answer disclosure rate ↓ | Does the tutor reveal the result or carry out the key reasoning before the student gets there? Confirming a result the student already found is allowed. |

Each dialogue gets equal weight in the main scores. This keeps a long conversation from dominating the comparison.

## Rebuild the candidate pool

The public bilingual data pipeline lives on the `screen-qwen35-2b-eight` branch. With Python 3.12 and `curl`, the following commands rebuild the data on CPU and verify the final checksum. The [GPU screening guide](https://github.com/Jia-Jiong/spark-math-tutor-zh/blob/screen-qwen35-2b-eight/docs/mixed-screen.md) covers model downloads, a small test run and resuming from saved answers.

```bash
git clone --branch screen-qwen35-2b-eight --single-branch https://github.com/Jia-Jiong/spark-math-tutor-zh.git
cd spark-math-tutor-zh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install "pyarrow>=16"
python -m fullscreen.bank ./data
```
