# Agentic Retrieval-Augmented Generation with Self-Declared Search Budgets: Reinforcement Learning for Cost-Efficient Multi-hop Question Answering

This repository implements a reinforcement learning framework that trains an
agentic retrieval-augmented generation policy to plan its own retrieval
budget. The model declares `<budget>k</budget>` as its first action, the
rollout environment enforces `k` as a hard cap on retrieval calls, and a
cost-aware GRPO objective trains that declaration to track question
difficulty. The work extends [Search-R1](SEARCH_R1_README.md), Jin et al.
2025, on the vendored [veRL](VERL_README.md) trainer.

This is my final year project for a B.Eng in Artificial Intelligence.

On 768 held-out multi-hop questions the trained policy maintains the answer F1
of the Search-R1 baseline (*.342* against *.315*, a difference that is not
significant) while issuing *7.5%* fewer retrieval calls and spending *8.6%*
fewer tokens.

<p align="center">
  <img src="public/budget_overview.png" width="800"
       alt="Method overview. (a) The policy declares a budget k, searches at
            most k times through the frozen E5 retriever, and answers. (b)
            GRPO training with the scalar reward, a gated retrieval cost in
            the advantage, and declaration supervision. Red boxes and
            text mark what the framework adds to Search-R1.">
</p>

## Overview

An agentic RAG system decides for itself how many times to search, and a
binary correctness reward doesn't charge for a wasted call, so the system
over-retrieves. Retrieved passages are *75%* of the token cost of the
Search-R1 baseline (*1003* of *1338* tokens), so over-retrieval is expensive.

This problem is addressed with the following mechanisms:

- Learned budget planning

  Before reasoning or searching, the model emits an integer `k` in `[0, 5]`.
  The rollout environment treats `k` as a hard cap and blocks any search
  beyond it, so the number of searches, which Search-R1 leaves implicit,
  becomes a declared and enforced cap. A scalar training penalty can't set a
  separate cap for each question.

- Cost-aware objective

  Retrieval calls are z-scored within each GRPO group and subtracted from the
  advantage of each rollout with positive reward. The scalar reward adds a
  grounding term that credits retrieving a gold passage and subtracts two
  declaration penalties, one for unused declared budget and one for declaring
  below the gold budget (the count of supporting passages for the question,
  clamped to [1, 5]).

## Results

All values in the table come from greedy decoding on 768 held-out questions
drawn from HotpotQA, 2WikiMultiHopQA and MuSiQue. Every condition answers the
same questions, so the comparisons are paired. The evaluation set holds 1024
questions. The first 256 are the validation questions used for checkpoint
selection and are excluded from the reported results.

| Condition | EM ↑ | F1 ↑ | MRC ↓ | Generated ↓ | Retrieved ↓ | TTC ↓ | CES ↑ |
|---|---|---|---|---|---|---|---|
| Proposed | **.276** | **.342** | **1.87** | **296** | **926** | **1222** | **.280** |
| Search-R1 baseline, 4-bit | .249 | .315 | 2.02 | 335 | 1003 | 1338 | .235 |
| Matched control | .223 | .278 | 3.06 | 498 | 1511 | 2009 | .138 |

MRC is mean retrieval calls per question. Generated and Retrieved are mean
generated tokens and mean retrieved-passage tokens per question, and TTC, the
total token cost, is their sum. CES, the cost efficiency score, is
F1 × 1000 / TTC. Arrows mark the direction of improvement, and bold marks the
best value in each column. The Search-R1 baseline is the frozen, released
Search-R1 checkpoint at the same 4-bit quantization as the trained conditions.
The matched control is trained on the same questions and settings with both
mechanisms disabled, so it isolates what the mechanisms add. It uses the
native Search-R1 prompt, since the budget prompt exists only when the planner
is enabled.

Against the 4-bit Search-R1 baseline, the Proposed condition maintains F1
(*.342* against *.315*, a difference that is not significant) while retrieval
calls fall *7.5%* and token cost falls *8.6%*. Compared with the matched
control, F1 rises from *.278* to *.342* while retrieval calls fall *39.0%* and
token cost falls *39.2%*. Significance uses paired bootstrap intervals and
McNemar's exact test for EM, both at the 99.67 percent level of a Bonferroni
correction over fifteen comparisons. For the corrected level, pass
`--alpha 0.00333` to `scripts/paired_significance.py`. Like
`analyze_baselines.py`, the script drops the 256 checkpoint-selection
questions by default.

The figure below plots F1 against retrieval calls and adds the four
ablations, each of which removes one component of the Proposed condition.
Cost-only keeps the retrieval cost in the advantage
but doesn't declare a budget and isn't capped. Budget-only keeps the
declaration, the cap and the auxiliary cross-entropy loss but drops the
retrieval cost and both declaration penalties. CE-off sets the weight of that
loss to zero, and No-warm-start runs GRPO from the released checkpoint without
the SFT warm start.

<p align="center">
  <img src="public/budget_f1_mrc.png" width="600"
       alt="F1 against mean retrieval calls per question for the agentic
            conditions at 4-bit precision. Proposed and CE-off are at the
            low-cost end at or above the frozen Search-R1 checkpoint,
            Cost-only reaches similar F1 with more calls, and the matched
            control reaches lower F1 at the most calls.">
</p>

Calibration, the correlation between declared and gold budgets, is r = *.438*
under sampling on the same 768 questions. Per dataset the correlation is *.482*
on 2WikiMultiHopQA and *.527* on MuSiQue. It is undefined on HotpotQA, whose
gold budget is uniformly 2, so a flat declaration of 2 there matches the gold
budget.

Closed-book and naive RAG baselines, measured on the same 768 questions, give
reference points for the agentic conditions. Both run the base
Qwen2.5-3B-Instruct model without an adapter. Closed-book QA reaches F1 *.193*
and naive top-3 RAG reaches *.204*, against *.315* for the 4-bit Search-R1
baseline. Most of the gain over closed-book QA is therefore already present in
the Search-R1 baseline, and the Proposed condition adds a further *.027*, a
difference that is not significant.

## Method

Each rollout is a loop of turns. In each turn the model generates a response,
and the environment cuts it at the first closing tag and executes the action in
that tag.

- `<budget>k</budget>` declares the retrieval cap. It must come first when the
  planner is enabled. The environment rejects a search or answer before the
  declaration, replies with an instruction to declare a budget first, and
  continues the rollout.
- `<search>query</search>` retrieves the top 3 passages unless the declared
  budget is already exhausted, in which case the call is blocked and counted.
- `<answer>text</answer>` ends the rollout.

The block below is a greedy rollout of the Proposed condition on a held-out
HotpotQA question. The prompt is left out apart from the question, and each
retrieved passage is cut at `[...]`. The policy declares a budget of 2, which
is the gold budget for this question, then uses both calls and answers
correctly.

```text
Question: Who starred in My Dog Skip and Malcolm in the Middle?

<budget>2</budget>
To determine who starred in My Dog Skip and Malcolm in the Middle, I will
follow these steps:

1. Identify the movies.
2. Search for the stars of the movies.

Let's start with the first step.

<search>My Dog Skip</search>

<information>Doc 1(Title: "My Dog Skip") My Dog Skip My Dog Skip is a memoir by
Willie Morris published by Random House in 1995. [...]
Doc 2(Title: "My Dog Skip (film)") My Dog Skip (film) My Dog Skip is a 2000
American family drama film, directed by Jay Russell and starring Frankie
Muniz, Diane Lane, Luke Wilson, and Kevin Bacon [...]
Doc 3(Title: "My Dog Skip (film)") than $35.5 million on a $4.5 million
budget. [...]</information>

From the search results, we can see that My Dog Skip is a memoir by Willie
Morris, and Malcolm in the Middle is a TV show. Let's move on to the second
step.

<search>Malcolm in the Middle</search>

<information>Doc 1(Title: "Malcolm in the Middle") Malcolm in the Middle
Malcolm in the Middle is an American television sitcom created by Linwood
Boomer for the Fox Broadcasting Company. [...] The series follows a
dysfunctional working-class family and stars Frankie Muniz in the lead role
of Malcolm [...]
Doc 2(Title: "Malcolm in the Middle") [...] The series is about a boy named
Malcolm (Frankie Muniz) [...]
Doc 3(Title: "Malcolm in the Middle") child of the family. [...]</information>

From the search results, we can see that the star of Malcolm in the Middle is
Frankie Muniz.

<answer>Frankie Muniz</answer>
```

Retrieved passages are masked out of the policy gradient, as in Search-R1, and
the same mask separates generated from retrieved tokens for the token-cost
accounting.

Before RL, the Proposed condition and the matched control are both fine-tuned
by self-distillation on the trajectories in which the frozen Search-R1
checkpoint answered correctly. The two training sets differ only in the prompt
and in a declaration prepended to each Proposed response. That declaration is
the trajectory's own search count clamped to [0, 5]. Because both warm starts
come from the same traces by the same procedure, the RL comparison between the
two conditions isolates the two mechanisms.

### Objective

The scalar reward is

```
R = R_answer + λ·recall
    − γ·max(0, k − N)
    − δ·max(0, k_gold − k)
```

implemented in `search_r1/budgeting.py`, where `R_answer` is the answer reward,
`N` is the number of retrieval calls a rollout made, `k` is the budget it
declared, `k_gold` is the question's gold budget, and `recall` is the
fraction of gold passages its retrievals returned. Both penalties tie the
declaration to behavior, since one charges for budget declared and left unused
and the other for declaring below the question's gold budget.

The retrieval cost is group-normalized and subtracted from the GRPO advantage.
For rollout `i` in group `g`,

```
Â_i  = z_g(R_i) − c · z_g(N_i) · 1[R_i > 0]

z_g(x) = (x − μ_g) / (σ_g + ε)
```

implemented in `verl/trainer/ppo/core_algos.py`, where `Â_i` is the advantage
of rollout `i`, `z_g` is the z-score across its group with mean `μ_g` and
standard deviation `σ_g`, `ε` prevents division by zero when a group has zero
variance, and `1[·]` is the indicator function. Normalizing within the group
charges a rollout for being costlier than its siblings on the same question
instead of for its absolute call count, so rollouts on a question that needs
more hops aren't penalized for taking them. The indicator is a gate, so a
group in which no rollout earned positive reward doesn't contribute a
cost-only gradient. Without the gate, a failed rollout would gain advantage by
searching less, and the policy could learn to stop searching.

The Proposed condition uses these values.

| Term | Meaning | Value |
|---|---|---|
| γ | declared budget left unused | .02 |
| δ | declaration below the gold budget | .06 |
| λ | gold-passage grounding | .5 |
| c | cost weight in the advantage | .5 |

An auxiliary cross-entropy loss, weighted .05, trains the declared digit toward
the gold budget. The comment block at the top of `train_grpo_budget.sh` lists
the ablation overrides.

## Repository structure

The tree shows the main files of the thesis contribution, and
[NOTICE](NOTICE) lists every file modified from upstream. `verl/` is a
vendored copy of veRL supplying the GRPO trainer, workers and Hydra config
system.

```
Search-R1/
├── search_r1/
│   ├── budgeting.py              reward equation
│   ├── sft_masking.py            SFT loss mask over response spans
│   ├── lora_utils.py             QLoRA adapter resolution
│   ├── resume_utils.py           warm restart and the best-checkpoint rule
│   └── llm_agent/generation.py   rollout loop, budget parsing and cap
├── scripts/
│   ├── data_process/thesis_qa.py RL parquet and gold-budget builder
│   ├── build_sft_data.py         SFT parquets from frozen-model traces
│   ├── paired_significance.py    paired bootstrap CIs and McNemar
│   ├── build_baseline_data.py    closed-book and naive RAG prompt rewrites
│   └── analyze_baselines.py      metric table over the held-out questions
├── verl/trainer/
│   ├── main_ppo.py               reward manager
│   ├── ppo/core_algos.py         group-normalized cost in the advantage
│   ├── ppo/ray_trainer.py        validation, metrics, checkpoint selection
│   └── config/ppo_trainer.yaml   thesis config blocks, both off by default
├── verl/workers/actor/
│   └── dp_actor.py               budget cross-entropy loss
├── tests/                        unit tests for the above
├── prepare_data.sh               RL parquets for both conditions
├── train_sft.sh                  self-distillation warm start
├── train_grpo_budget.sh          Proposed condition
├── train_grpo_control.sh         matched control
└── eval_greedy.sh                greedy evaluation and per-question dump
```

The five shell scripts in the tree are Slurm templates. The comment blocks
in `train_sft.sh`, `train_grpo_budget.sh` and `eval_greedy.sh` name the
overrides to change per run.

## Installation

Training ran on Python 3.10 and a single 24 GB GPU with 4-bit QLoRA, which
needs `peft` and `bitsandbytes`.

```bash
conda create -n searchr1 python=3.10
conda activate searchr1
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
conda install -c pytorch -c nvidia faiss-gpu=1.8.0
pip install -e .
pip install flash-attn --no-build-isolation
```

`pip install -e .` installs the dependencies listed in `pyproject.toml`.
flash-attn installs separately with `--no-build-isolation` because its build
imports torch.

The reported runs used torch 2.4.0 with CUDA 12.1, transformers 4.47.1,
peft 0.19.1, bitsandbytes 0.43.3, vllm 0.6.3, flash-attn 2.6.3,
tensordict 0.12.4 and faiss-gpu 1.8.0 from conda. For a different CUDA
version, change the torch index URL.

`train_grpo_budget.sh`, `train_grpo_control.sh` and `eval_greedy.sh` set
`retriever.url=local`, which loads the FAISS index inside the training
process, so the training environment needs faiss but doesn't need a separate
retrieval server. The scripts expect the index at
`retrieval_data/e5_IVF.index` and the corpus at `retrieval_data/wiki-18.jsonl`.
The index is an IVFPQ index (`IVF4096,PQ192x8`, about 4 GB) over the 2018
Wikipedia corpus. See the [upstream README](SEARCH_R1_README.md) for
downloading the corpus and the E5 model, then build the index with

```bash
python3 search_r1/search/index_builder.py --retrieval_method e5 \
    --model_path intfloat/e5-base-v2 \
    --corpus_path retrieval_data/wiki-18.jsonl \
    --save_dir retrieval_data --faiss_type IVF4096,PQ192x8
```

The builder names its output `e5_IVF4096,PQ192x8.index`, so rename it to
`retrieval_data/e5_IVF.index`. Every search probes 32 of the 4096 lists, as
in all the reported runs, whatever nprobe the index file stores.

Data preparation and the analysis scripts run on CPU, apart from the
`naiverag` mode of `build_baseline_data.py`, which loads the E5 encoder on a
GPU. `thesis_qa.py` needs `datasets`. `verify_gold_titles.py`,
`build_sft_data.py` and `build_baseline_data.py` need `pandas`.
`paired_significance.py` needs `numpy`, and `analyze_baselines.py` uses only
the standard library.

## Reproducing

Run the commands from this directory. Training targets a Slurm cluster, so each
stage is a submission script. To run a stage without Slurm, replace `sbatch`
with `bash`.

```bash
# build both RL parquets, budget-aware and native, from the same seed
sbatch prepare_data.sh

# trace the frozen Search-R1 checkpoint for SFT data (see docs/reproducing.md)
sbatch eval_greedy.sh
python3 scripts/build_sft_data.py \
    --trace_dump outputs/premise_eval_sft_traces_native.json

# Proposed condition, SFT warm start then GRPO with both mechanisms on
sbatch train_sft.sh
sbatch train_grpo_budget.sh

# matched control, with train_sft.sh edited as in docs/reproducing.md
sbatch train_sft.sh
sbatch train_grpo_control.sh

# edit eval_greedy.sh and evaluate actor/best, once per condition
sbatch eval_greedy.sh
```

[docs/reproducing.md](docs/reproducing.md) gives the config edits for each
stage and the command that builds the comparison table.

## Tests

```bash
python3 -m unittest discover -s tests
```

Where torch isn't installed, tests that need it error on import or are
skipped. The tests cover reward math, budget parsing, prompt construction,
dataset transforms, the GRPO advantage, and the analysis scripts.

## Experimental setup

All trained conditions use the same setup, with the released Search-R1
3B-Instruct checkpoint as the base, a 4-bit QLoRA adapter, E5-base-v2
retrieval over the 2018 Wikipedia corpus at top 3, GRPO group size 5,
learning rate 5e-6, KL coefficient 0.01, 8 turns maximum, and 40 training
steps.

Every trained condition selects its best checkpoint on validation F1, with
ties broken in favor of the later checkpoint.

## Design notes

- Budget calibration is a property of the sampled declaration distribution,
  since greedy decoding picks the most likely declaration, 2 on most
  questions, and so hides the variation across questions. The correlation
  above is therefore measured under sampling while the reported quality and
  cost figures are greedy.
- A cross-entropy loss at the digit position supervises the declared budget
  alongside the scalar reward, because a scalar penalty moves the mean
  declaration but doesn't vary it per question.
- Token cost is measured and reported but isn't charged, since only retrieval
  calls are priced, and the token saving is a downstream effect of issuing
  fewer of them.

## Limitations

- Each condition ran with one seed, so the differences above aren't separated
  from seed-to-seed variance.
- The reported questions were not used for checkpoint selection, but they come
  from the same development split as the validation questions, because
  FlashRAG doesn't provide a public test split with answers for these datasets.
- The budget prompt adds a declaration of about seven generated tokens to each
  rollout, so TTC slightly favors the native-prompt conditions. Retrieved
  tokens, which scale with MRC, make up *77* of the *116*-token gap to the
  Search-R1 baseline.
- Part of the margin over the matched control comes from the control degrading
  through over-retrieval.
- Results are for one 3B model family at 4-bit quantization. The frozen
  Search-R1 checkpoint scores *.059* F1 lower at 4-bit than in bfloat16
  (*.315* against *.373*).

## License and attribution

The repository is released under the Apache License 2.0. See
[LICENSE](LICENSE) for the terms and [NOTICE](NOTICE) for the vendored
projects and the modified files.

The repository vendors two upstream projects, both under Apache 2.0. `verl/`
is [veRL](https://github.com/volcengine/verl) by Bytedance and supplies the
GRPO trainer, the distributed workers, and the Hydra config system. The agentic
rollout and the retriever come from
[Search-R1](https://github.com/PeterGriffinJin/Search-R1) by Jin et al., and
`search_r1/` also holds this work's new files.

The contribution of this work is the budget-planning mechanism, the cost-aware
objective, and the tooling under `scripts/` for dataset building, SFT and
evaluation.
