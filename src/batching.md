title: Batching: one trip for many people
sum: The biggest win in serving. Why a card should never work for one person alone, why simple groups waste most places, and how continuous batching fills every place in every step.
words: batching static batching dynamic batching continuous batching in-flight batching iteration-level scheduling orca padding throughput batch size max_num_seqs concurrent requests
---
In every decode step the card [fetches all weights](memory-bound.html): 16 GB for our 8B model. For one user that is one token. But the same trip can serve 32 users, because the weights are the same for everybody. This is **batching**: several requests share a step.

> ex: A ski lift|A lift with cabins turns all day. If only one person sits in it, it costs the same as with a hundred. The question is how you fill it. You can wait until a whole group has arrived and take the next group when **all** are at the top. Or you let one person get in as soon as one gets out.

::bars Tokens per second from one H100 with Llama 3.1 8B (calculated)
1 user | 205 | 205 | hot
8 users | 1,476 | 1476 | warm
32 users | 4,384 | 4384 | good
128 users | 8,643 | 8643 | good
::

32 users get 21 times as many tokens from the same card. Each of them still has 137 tokens per second, faster than anybody can read. So filling the places is the most important job of a server.

## Static batching: the group waits for the slowest
The simplest way: collect three requests, run them until **all** are finished, take the next three.

::batch Static batching with 3 places and 7 requests: 17 steps
x: steps
row Place 1: Ap, A, A, A, A, A, A, A, A, A*, Dp, D, D*, -, Gp, G, G*
row Place 2: Bp, B*, -, -, -, -, -, -, -, -, Ep, E*, -, -, -, -, -
row Place 3: Cp, C, C*, -, -, -, -, -, -, -, Fp, F, F, F*, -, -, -
say: p=reads the prompt, d=writes, i=empty
order: A, B, C, D, E, F, G
::

B was ready after 2 steps, but its place stays empty until A has finished. And D stands outside the whole time, although two places are free. The problem is special for text: nobody knows how long an answer will be. "Yes" has one token, an essay 2,000.

## Continuous batching: get in when somebody gets out
In 2022 the paper **Orca** turned the idea around: do not plan whole requests, plan **every single step**. After each step the server asks: who is finished? Who is waiting? Is there room?

::batch The same 7 requests with continuous batching: 10 steps
x: steps
row Place 1: Ap, A, A, A, A, A, A, A, A, A*
row Place 2: Bp, B*, Dp, D, D*, Fp, F, F, F*, -
row Place 3: Cp, C, C*, Ep, E*, Gp, G, G*, -, -
say: p=reads the prompt, d=writes, i=empty
order: A, B, C, D, E, F, G
::

::flow The loop that runs before every step
Waiting line:c@0,0 | Choose: who may come in?:hl@1,0 | One step for all in the group:s@2,0
Finished ones leave:ok@1,1 | New token for each:p@2,1
Waiting line > Choose: who may come in?
Choose: who may come in? > One step for all in the group
One step for all in the group > New token for each
New token for each > Finished ones leave
Finished ones leave > Choose: who may come in?: places are free
::

This is called **continuous batching**. Other names are iteration-level scheduling and, at NVIDIA, in-flight batching. Every serving engine works like this today.

How much does it bring? The more different the lengths, the more. A small simulation with 32 places:

```python
import heapq
import numpy as np

rng = np.random.default_rng(1)
length = np.maximum(1, rng.exponential(300, 3200).astype(int))   # 3,200 answers

static = sum(length[i:i + 32].max() for i in range(0, 3200, 32)) # wait for the longest

places = [0] * 32                                 # when is each place free again?
for n in length:                                  # the next one takes the first free place
    heapq.heappush(places, heapq.heappop(places) + int(n))

print(static, max(places), round(static / max(places), 1))       # 118802 29939 4.0
print(round(length.sum() / static / 32, 2))                      # 0.25 of the places used
```

::bars Steps for 3,200 answers with 300 tokens on average
Static, 25% of the places used | 118,802 | 118802 | hot
Continuous, 98% used | 29,939 | 29939 | good
::

Four times the work from the same card, without touching the model.

## How do texts of different length fit together?
Old systems needed a rectangle. Short prompts were filled up with a special token `[PAD]`, and the card calculated all this air. Engines of today write all tokens in **one long row** and remember which token belongs to whom:

::cells Three prompts with 5, 2 and 3 tokens
row Padded: A1:ok, A2:ok, A3:ok, A4:ok, A5:ok, B1:cool, B2:cool, PAD:hot, PAD:hot, PAD:hot, C1:warm, C2:warm, C3:warm, PAD:hot, PAD:hot
row Packed: A1:ok, A2:ok, A3:ok, A4:ok, A5:ok, B1:cool, B2:cool, C1:warm, C2:warm, C3:warm
row Position: 0, 1, 2, 3, 4, 0, 1, 0, 1, 2
note: 15 places for 10 tokens, or 10 places for 10 tokens.
::

The weights do not care: every token meets them alone. Only [attention](attention-idea.html) must keep the users apart, and it looks up the right [KV cache](kv-cache.html) for each one. In a decode step each user adds one token to the row, no matter how long the text is.

## Dynamic batching: wait a moment
For models that answer in **one** pass (embeddings, picture recognition, sorting search results) there is a third way. Collect for a few milliseconds, or until the group is full:

::lanes Collect for at most 10 ms, then go
x: 0, 10 ms, 20 ms, 30 ms, 40 ms
lane Request 1 :: 0-1 wait:dim; 1-2 pass:ok
lane Request 2 :: 0.4-1 wait:dim; 1-2 pass:ok
lane Request 3 :: 0.8-1 :dim; 1-2 pass:ok
lane Request 4 :: 1.3-2.3 wait:dim; 2.3-3.3 pass:ok
::

::stack Four ways to serve
cols: Way | Rule | Good for
{plain} None | one after the other | a test on your laptop
{hot} Static | a fixed group, wait for the last one | big jobs over night with equal lengths
{tcp} Dynamic | wait some milliseconds, then go | models with one pass
{good} Continuous | new decision in every step | all text generation
::

## What limits the size of the group?
::stack Three walls
cols: Wall | What happens | Where you read about it
{hot} Memory | the [KV caches](kv-cache-size.html) of all users must fit | [PagedAttention](paged-attention.html)
{warm} Time per step | more users, longer steps: TPOT grows | [latency or throughput](latency-or-throughput.html)
{tcp} Long prompts | a newcomer with a long text stops all others | [chunked prefill](chunked-prefill.html)
::

In vLLM the largest group is called `max_num_seqs`. Usually the memory is the first wall.

> tip: Say it like this in an interview|"Decode is limited by memory bandwidth, so batching shares the weight reads between users. Static batching wastes slots, because output lengths differ and are unknown. Continuous batching schedules per iteration: finished sequences leave and new ones join after every step, which keeps the batch full. The limits are KV cache memory, the TPOT target and interference from long prefills."

!! A batch shares the trip to the weights: 32 users get about 21 times as many tokens from a card as one user.
!! Static batching waits for the longest answer. In our simulation 75% of the places stayed empty.
!! Continuous batching decides again after every step who leaves and who comes in.

?? Why is batching so good in decode?
The weights are fetched once per step, no matter how many users share it.
?? Why is static batching bad for text, but fine for pictures?
Answers have different, unknown lengths. A picture model needs one pass for everybody.
?? What does the scheduler do between two steps?
It lets finished requests leave and new ones come in, if there is room.
?? What is padding, and why do engines avoid it?
Filling short texts with empty tokens to get a rectangle. The card would calculate them for nothing.
?? You double the group. What gets better and what gets worse?
More tokens per second in total. But each step takes longer, so each user gets the text more slowly.
