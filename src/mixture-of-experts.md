title: Mixture of experts (MoE): large, but only a part works
sum: Instead of one feed-forward part the model has many, and a small router picks a few for each token. So a model can know as much as a giant and calculate like a small one. The bill is paid in memory.
words: mixture of experts moe router gating top-k experts sparse active parameters total parameters load balancing deepseek mixtral qwen kimi shared expert
---
A larger model knows more, but each token costs more work. Can you have the knowledge without the work? Yes, if not every part of the model works on every token. That is a **mixture of experts** (MoE). Most of the largest open models of 2025 and 2026 are built this way.

> ex: A hospital|It has 256 doctors. You do not see all of them. At the door somebody looks at you for two seconds and sends you to the 8 who fit. The hospital knows a lot, and still your visit is short. But all 256 doctors need a room.

## From one feed-forward part to many
In a normal block all tokens go through the same [feed-forward network](feed-forward.html). In a MoE block there are many of them, called **experts**. A tiny network, the **router**, gives each expert a score for this token. Only the best few do the work.

::flow One token in a MoE block: 2 of 4 experts work
Token:c@0,1 | Router:hl@1,1 | Expert 1:x@2,0 | Expert 2:ok@2,1 | Expert 3:x@2,2 | Expert 4:ok@2,3
Weighted sum:s@3,1
Token > Router
Router +> Expert 2: 0.7
Router +> Expert 4: 0.3
Expert 2 > Weighted sum
Expert 4 > Weighted sum
::

::steps What the router does
Score | One small multiplication: token × router table | one score per expert
Choose | Keep the best k, for example 8 of 256 | **top-k**
Share | Softmax over the chosen ones | weights such as 0.7 and 0.3
Add | Results of the chosen experts × their weights | one vector, as always
::

Attention is not changed. Only the feed-forward part is replaced.

## Two sizes that you must keep apart
::stack Total and active parameters
cols: Model | Total | Active per token | Experts, chosen
{plain} Mixtral 8x7B (2023) | 47 billion | 13 billion | 8, choose 2
{plain} gpt-oss-120b (2025) | 117 billion | 5 billion | 128, choose 4
{plain} DeepSeek-V3 (2024) | 671 billion | 37 billion | 256 + 1, choose 8 + 1
{hot} Kimi K3 (2026) | 2,800 billion | 104 billion | 896, choose 16
::

**Total** says how much memory you need. **Active** says how much is calculated per token.

::mem Memory: every expert must be there, because any token may need it (4 bit)
unit: GB
max: 350
bar DeepSeek-V3 :: 18 active:hot; 318 waiting:cool
bar Dense model with 37B :: 18 all active:ok
::

So a MoE model answers with the speed of a small model and needs the memory of a giant.

## Do the maths for DeepSeek-V3
One expert has three tables: 3 × 7,168 × 2,048 = 44 million parameters. In a block there are 257 of them, and 58 blocks are built this way.

::cells Parameters in the experts of DeepSeek-V3
row One expert: 44 million:cool
row One block: 257 experts:cool, 11.3 billion:warm
row 58 blocks: 656 of 671 billion:hot
row Used per token and block: 9 experts:ok, 0.4 billion:ok
note: 98% of the model is experts. For one token only 9 of 257 are touched.
::

One of the 257 is a **shared expert**: it works on every token and keeps the general knowledge, so that the others can specialise.

## The hard part: keeping all experts busy
If the router always sends everything to the same three experts, these are overloaded and the others never learn anything.

::bars Tokens per expert: bad routing and good routing (1,000 tokens, 4 experts)
Bad: expert 1 | 820 | 820 | hot
Bad: expert 2 | 130 | 130
Bad: expert 3 | 40 | 40
Bad: expert 4 | 10 | 10
Good: each expert | about 250 | 250 | good
::

So in training a small extra push is given to experts that have too little to do. DeepSeek adds a small bonus to their score and takes it away from the busy ones.

## What it means for a server
::stack MoE seen from the person who runs it
cols: What | How it is
{good} Work per token | Small, so answers are quick
{good} Many users | All experts are busy, very cheap per token
{hot} Memory | Huge, often many cards for one model
{hot} One user alone | The cards are nearly idle, because only few experts work
{warm} Between the cards | Tokens must travel to the experts they need, and back
::

A MoE model is at its best with **many** requests at the same time. Then the tokens spread over all experts. How to put the experts on the cards is a lesson of its own: [serving a MoE model](moe-serving.html).

## In Python
```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def moe(x, router, experts, k=2):
    scores = router @ x                          # one score per expert
    best = np.argsort(scores)[-k:]               # the k best ones
    weights = softmax(scores[best])
    out = sum(w * experts[i](x) for w, i in zip(weights, best))
    return out, best

rng = np.random.default_rng(3)
tables = [rng.normal(size=(8, 8)) for _ in range(4)]
experts = [lambda x, T=T: np.maximum(0, T @ x) for T in tables]    # 4 small networks
router = rng.normal(size=(4, 8))
for _ in range(3):
    out, used = moe(rng.normal(size=8), router, experts)
    print("experts", sorted(int(i) for i in used), "result", out.shape)
```
Every token prints another pair of experts. The two others are not calculated at all.

> warn: An expert is not a subject|It sounds as if one expert knows cooking and another one law. In real models experts specialise in things like punctuation, numbers or certain word forms, often without a name we could give.

## The official words
| They say | It means |
| **Gating network** | Another name for the router |
| **Sparse model, dense model** | Only some weights work for a token, or all of them |
| **Top-k routing** | The k experts with the highest scores get the token |

!! In a mixture of experts a router sends each token to a few of many feed-forward networks.
!! Total parameters decide the memory, active parameters decide the work per token.
!! MoE models need large batches to be cheap, because only then all experts have something to do.

?? Which part of the block is replaced by experts?
The feed-forward network. Attention stays the same.
?? DeepSeek-V3 has 671 billion parameters. How many are used for one token?
About 37 billion.
?? Why must all experts be in memory if only 8 of 256 are used?
The next token may need other experts, and loading them first would take far too long.
?? What happens without load balancing in training?
A few experts get nearly all tokens and the others learn nothing.
?? Is a MoE model cheap if only one person uses it?
No. You need the memory of the whole model, while most of it does nothing.
