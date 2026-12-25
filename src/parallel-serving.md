title: Model parallelism: one model on many cards
sum: A 70B model does not fit on one card. Four ways to use several cards: copies, cutting every matrix, an assembly line, and splitting by experts or text. What must be exchanged, and why eight cards are not eight times faster.
words: tensor parallelism pipeline parallelism data parallelism model parallel sharding all-reduce nvlink infiniband tensor_parallel_size megatron column row split multi-gpu multi-node context parallel
---
Llama 3.1 70B needs [141 GB](count-parameters.html) in BF16. An H100 has 80 GB. So the model must be spread over several cards. But also a small model may need more cards, because too many people want it. There are four ways, and interviewers love to ask for the difference.

> ex: Moving house|You have too much for one person. **Copies**: three families move at the same time, each with its own helper. **Cutting**: four people lift one piano together, nobody can stop alone. **Assembly line**: one carries to the door, one to the car, one puts it in. All three are "working in parallel", but they solve different problems.

::stack Four ways to use many cards
cols: Way | What each card has | What it solves
{good} Copies (data parallel) | the whole model, other users | more users
{hot} Cut (tensor parallel) | a slice of every matrix | model too big, or too slow
{tcp} Line (pipeline parallel) | some of the blocks | model too big for one machine
{app} [Experts](moe-serving.html) (expert parallel) | some of the experts | very large MoE models
::

## Cutting a matrix
The heart of a model is "vector × matrix". Cut the matrix into two halves with half of the columns each. Every card calculates its part, and both parts together are the full answer:

::matrix Cut by columns: every card gives a part of the result
[x]
1, 2
op ×
[card 1]
1:cool, 0:cool
0:cool, 1:cool
op and
[card 2]
2:warm, 1:warm
1:warm, 3:warm
op =
[result]
1:cool, 2:cool, 4:warm, 7:warm
::

In the [feed-forward part](feed-forward.html) a second matrix follows. This one is cut by **rows**, so each card can go on with its own half and needs nothing from the other:

::matrix Then cut by rows: every card gives a part of the sum
[card 1 has]
1:cool, 2:cool
op ×
[rows 1 and 2]
1:cool, 0:cool
0:cool, 1:cool
op =
[part 1]
1:cool, 2:cool
br
[card 2 has]
4:warm, 7:warm
op ×
[rows 3 and 4]
1:warm, 1:warm
0:warm, 1:warm
op =
[part 2]
4:warm, 11:warm
note: Part 1 + part 2 = 5, 13. Only here must the cards talk: everybody needs the sum. It is called all-reduce.
::

```python
import numpy as np

x = np.array([1, 2])
W1 = np.array([[1, 0, 2, 1], [0, 1, 1, 3]])
W2 = np.array([[1, 0], [0, 1], [1, 1], [0, 1]])
print(x @ W1 @ W2)                                      # one card: [ 5 13]

part1 = (x @ W1[:, :2]) @ W2[:2]                        # card 1 never sees the rest
part2 = (x @ W1[:, 2:]) @ W2[2:]                        # card 2
print(part1, part2, part1 + part2)                      # [1 2] [ 4 11] [ 5 13]
```

In [attention](multi-head.html) it is even easier: each card takes some of the heads, with their part of the KV cache. That is why the number of cards must fit into the number of heads: 64 heads on 2, 4 or 8 cards, but not on 3.

::flow One block on two cards: two exchanges
Card 1: heads 1 to 32:s@0,0 | sum:hl@1,0 | Card 1: half of the FFN:s@2,0 | sum 2:hl@3,0
Card 2: heads 33 to 64:w@0,1 | Card 2: half of the FFN:w@2,1
Card 1: heads 1 to 32 > sum
Card 2: heads 33 to 64 > sum
sum > Card 1: half of the FFN
sum > Card 2: half of the FFN
Card 1: half of the FFN > sum 2
Card 2: half of the FFN > sum 2
::

## How fast is it?
::mem Llama 3.1 70B in BF16: what is left for the cache?
unit: GB
max: 80
bar 2 cards, each :: 70.6 weights:cool; 9.4 almost nothing left:hot
bar 4 cards, each :: 35.3 weights:cool; 44.7 KV cache and rest:ok
bar 8 cards, each :: 17.6 weights:cool; 62.4 KV cache and rest:ok
::

Each card has only its slice to fetch, so a step becomes shorter. But 80 blocks × 2 exchanges = 160 times all cards must wait for each other. We assume 15 millionths of a second each, 2.4 ms per step:

::bars Tokens per second for one user (calculated)
4 cards, without exchange | 95 | 95 | cool
4 cards, with exchange | 77 | 77 | good
8 cards, without exchange | 190 | 190 | cool
8 cards, with exchange | 130 | 130 | warm
::

Twice the cards, but only 1.7 times the speed. With more cards the slices get smaller, but the talking stays. So one user can never be made fast without limit.

## The assembly line
**Pipeline parallel** cuts between the blocks: card 1 has blocks 1 to 40, card 2 has 41 to 80. One vector per token goes over, once per step. That is very little, so a slow network is enough. But one user wins nothing, because the cards work one after the other. It pays only when several groups are on the way:

::lanes Two machines in a line
x: 0, 10 ms, 20 ms, 30 ms, 40 ms, 50 ms
lane Machine 1, blocks 1 to 40 :: 0-1 group A:cool; 1-2 group B:warm; 2-3 A:cool; 3-4 B:warm; 4-5 A:cool
lane Machine 2, blocks 41 to 80 :: 1-2 group A:cool; 2-3 group B:warm; 3-4 A:cool; 4-5 B:warm
::

## Near and far
The speed between the cards decides which way fits:

::bars GB per second between two cards, in one direction
NVLink inside a machine (H100) | 450 | 450 | good
PCIe 5 plug, no NVLink | 64 | 64 | warm
Network with 400 Gbit/s | 50 | 50 | hot
::

So the rule of thumb, also in the documentation of vLLM: **cut inside a machine, line between machines**.

::flow Which way for you?
Fits on one card?:p@0,0 | Fits in one machine?:p@1,0 | Cut inside + line between machines:hl@2,0
One card. More users: copies:ok@0,1 | Cut over 2, 4 or 8 cards:ok@1,1
Fits on one card? > Fits in one machine?: no
Fits on one card? > One card. More users: copies: yes
Fits in one machine? > Cut over 2, 4 or 8 cards: yes
Fits in one machine? > Cut inside + line between machines: no
::

In vLLM: `--tensor-parallel-size 4`, `--pipeline-parallel-size 2`, `--data-parallel-size 4`. All three can be combined. And for texts with a million tokens you can also split the **text** over cards ([context parallel](long-context.html)).

> note: First make it smaller|In [4 bits](quantization.html) the 70B model needs 40 GB and fits on **one** H100. No exchange, no fourth card to pay. Always check this first.

> tip: Say it like this in an interview|"Data parallelism replicates the model for throughput. Tensor parallelism shards every layer, with two all-reduces per block, so it needs NVLink and lowers latency until communication dominates. Pipeline parallelism splits by layers, needs little bandwidth and helps capacity and throughput, but not single-request latency. My default: TP within the node, PP across nodes, replicas on top. And I try quantization before adding GPUs."

## The official words
| They say | It means |
| **tensor_parallel_size** | vLLM's setting: over how many cards each table is cut |
| **Interconnect** | General word for the wires between cards and servers |
| **InfiniBand** | A very fast network between servers |
| **Megatron-LM** | The work of NVIDIA (2019) that made this way of cutting known |

!! Copies bring more users, cutting makes a big model possible and faster, a line connects machines.
!! Cutting needs two exchanges per block. That is why it wants NVLink, and why 8 cards are not twice as fast as 4.
!! Before you add cards, check if a quantized model fits on one.

?? Which way makes the answer for a single user faster?
Cutting (tensor parallel). Copies and a line do not.
?? What happens in an all-reduce?
All cards add up their partial results, and everybody gets the sum.
?? Why can you not cut 64 heads over 3 cards?
64 is not divisible by 3. The heads could not be shared equally.
?? You have two machines with 8 cards each and a model with 900 GB. What do you do?
Cut over the 8 cards inside each machine, and a line of two parts between them.
?? What does each card keep of the KV cache when the model is cut?
The keys and values of its own heads.
