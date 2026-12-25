title: Serving a mixture of experts on many cards
sum: DeepSeek, Kimi and most large models use only a few percent of their weights per token. That sounds cheap, but the weights must lie somewhere, and tokens must travel to their experts. How large services do it.
words: mixture of experts serving expert parallelism ep eplb load balancing all-to-all nvl72 wide ep deepep dual batch overlap deepseek kimi moe cpu offload experts hot expert redundant
---
A [mixture of experts](mixture-of-experts.html) has many feed-forward parts in each block and uses only a few of them per token. DeepSeek-V3 has 671 billion parameters, but a token meets only 37 billion. That is a gift for the calculating units. For the memory it is a problem: all 671 GB (in FP8) must be there, because the next token may want any expert.

> ex: A hospital with specialists|256 doctors work here, and every patient sees 8 of them. Nobody knows before which 8. If there is one patient, 248 doctors sit around. If there are thousands, all are busy, but now the patients run through the corridors, and in front of two famous doctors there is a long line.

These are the three problems of this page: empty rooms, long corridors, and famous doctors.

## Problem 1: one user is a waste
::cells One block with 16 experts, each token chooses 2
row "The": E1, E2, E3:ok, E4, E5, E6, E7, E8, E9:ok, E10, E11
row "soup": E1, E2, E3, E4:cool, E5, E6, E7, E8, E9:cool, E10, E11
row "burned": E1:warm, E2, E3, E4, E5, E6:warm, E7, E8, E9, E10, E11
note: 11 of the 16 are drawn. Each token takes its own way.
::

In one step all tokens of all users go through the block together. How many of the 256 experts are needed by at least one of them?

::curve DeepSeek-V3: experts that are needed in one block and one step
x: tokens in the step (users)
y: needed experts in %
xr: 1, 256
yr: 0, 100
xlog
xt: 1=1, 4=4, 16=16, 64=64, 256=256
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line needed experts [hot]: 1 3.1, 2 6.2, 4 11.9, 8 22.4, 16 39.8, 32 63.8, 64 86.9, 128 98.3, 256 100
mark 32 63.8 br: 32 users: two thirds must be fetched
::

Read this curve carefully. With few users you fetch little, but each expert works for one single token, and [batching](batching.html) brings nothing. With 256 users every expert is fetched, and it serves 8 tokens on average. So these models need **very many users at the same time** to be cheap.

## The answer: give each card a few experts
This is **expert parallelism**. The experts are spread over many cards. The small rest (attention, KV cache) is on every card, and each card has its own users:

::flow One token visits its experts
Card 5: attention for Anna:hl@1,0
Card 2: expert 17:s@0,1 | Card 5: shared expert:s@1,1 | Card 9: expert 203:s@2,1
Card 5: add up the answers:ok@1,2
Card 5: attention for Anna > Card 2: expert 17: vector
Card 5: attention for Anna > Card 5: shared expert
Card 5: attention for Anna > Card 9: expert 203: vector
Card 2: expert 17 > Card 5: add up the answers: result
Card 5: shared expert > Card 5: add up the answers
Card 9: expert 203 > Card 5: add up the answers: result
::

DeepSeek described its own service in 2025. For reading and writing it uses [separate groups](disaggregation.html):

::stack How DeepSeek places its 256 experts per block
cols: Group | Cards | On every card
{warm} Reading | 32 | 9 experts of each block + the shared one
{good} Writing | 144 | 2 experts of each block + the shared one
::

With only 2 experts per card and block, little must be fetched per step. And 144 cards collect so many users that each expert has enough work.

## Problem 2: the corridors
Every token must send its vector to 8 experts and get 8 results back, in each of the 58 MoE blocks. With 100 users per card this makes 1 GB **per step and card**:

::bars Time for sending in every step (1 GB per card)
Network with 400 Gbit/s | 20 ms | 20 | hot
NVLink in a rack with 72 cards (GB200) | 1.1 ms | 1.1 | good
::

That explains why everybody talks about racks like the NVL72: 72 cards are connected as if they were in one machine. And without such a rack there is a trick: split the users into two halves. While one half calculates, the other half sends:

::lanes Two halves take turns
x: 0, 1, 2, 3, 4, 5, 6
lane Half A :: 0-1 calculate:ok; 1-2 send:warm; 2-3 calculate:ok; 3-4 send:warm; 4-5 calculate:ok; 5-6 send:warm
lane Half B :: 1-2 calculate:cool; 2-3 send:warm; 3-4 calculate:cool; 4-5 send:warm; 5-6 calculate:cool
::

## Problem 3: famous experts
Some experts are chosen much more often than others. The step ends when the **slowest** card is ready, so one overloaded card stops all others. The cure: make extra copies of the busiest experts, and mix loud and quiet ones on each card.

```python
import numpy as np

rng = np.random.default_rng(4)
load = rng.permutation(1 / np.arange(1, 33) ** 0.8)       # some experts are popular
load = 100 * load / load.sum()                            # % of all the work

before = load.reshape(8, 4).sum(1)                        # 8 cards, 4 experts each
print(before.round(1), "slowest:", before.max().round(1))

copies = np.ones(32, int)
for _ in range(8):                                        # 8 more copies of the busiest
    copies[np.argmax(load / copies)] += 1
parts = [load[e] / copies[e] for e in range(32) for _ in range(copies[e])]

cards = [[] for _ in range(8)]
for part in sorted(parts, reverse=True):                  # the biggest part first,
    free = [c for c in cards if len(c) < 5]
    min(free, key=sum).append(part)                       # always to the emptiest card
after = np.array([sum(c) for c in cards])
print(after.round(1), "slowest:", after.max().round(1))
```

::bars Work of the slowest of 8 cards (12.5% would be perfect)
Experts simply in order | 25.1% | 25.1 | hot
With 8 extra copies, well mixed | 12.6% | 12.6 | good
::

The slowest card has half as much to do, so the whole step is up to twice as fast. DeepSeek keeps 32 such extra experts per block and measures again and again which ones are popular. Then the experts move.

## And at home?
A model with experts can be a good choice for one machine, too. Few weights are used per token, so writing for one person is quick. The trick: put the attention on the card, and the experts into the large, slower normal memory.

::mem gpt-oss-120b (about 65 GB, 5 billion active parameters)
unit: GB
max: 80
bar One H100 :: 65 everything on the card:ok; 15 KV cache:cool
bar Home card with 24 GB :: 24 attention, KV cache, some experts:hot
bar + normal memory :: 47 the other experts:warm
::

In llama.cpp the option is called `--n-cpu-moe`.

::stack What is different from a normal model?
cols: Question | Normal model | Model with experts
{hot} What limits the size? | the calculating units | the memory
{warm} How many users? | 30 to 100 are fine | the more the better
{tcp} Exchange between cards | two sums per block | every token travels to its experts
{good} New trouble | none | overloaded experts
::

> tip: Say it like this in an interview|"MoE saves compute, not memory. I shard experts across many GPUs with expert parallelism and keep attention data-parallel, so every GPU has its own requests and KV cache. That needs an all-to-all in every layer, so it wants NVLink at rack scale or overlapping communication. The step time is set by the busiest expert, so I replicate hot experts and rebalance. And I need large batches, because otherwise each expert sees too few tokens."

## The official words
| They say | It means |
| **Expert parallelism (EP)** | The experts lie on different cards. "Wide EP" means very many cards |
| **Expert parallel load balancer (EPLB)** | It gives popular experts a second copy |
| **Redundant experts** | These second copies |
| **DeepEP** | DeepSeek's open library for this quick exchange |

!! All experts must lie in the memory, although a token needs only a few percent of them.
!! Expert parallelism spreads the experts over many cards; tokens travel to them and back in every block.
!! The busiest card decides the speed. Copies of popular experts keep the work even.

?? Why is one user on a huge MoE model so expensive?
The weights need many cards, and each fetched expert works for only one token.
?? What travels between the cards in expert parallelism?
The vectors of the tokens to their experts, and the results back.
?? How can you hide the time for sending?
Split the users into two halves. One calculates while the other sends.
?? A card is always 50% later than the others. What do you check?
Whether a very popular expert lies on it.
?? Which part of a MoE model would you keep on a small card at home?
The attention and the KV cache. The experts can lie in normal memory.
