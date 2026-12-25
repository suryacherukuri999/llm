title: The last day: everything on one page
sum: The evening before the interview. Formulas, numbers, a table that shows which trick helps where, five drawings, one sentence for each big idea, and a plan for people with only three days.
words: cheat sheet summary last day revision formulas numbers to know interview tomorrow checklist one page llm inference quick reference three day plan
---
Do not learn anything new today. This page only brings back what you have already understood. Read it slowly in the evening, say it once out loud, sleep, and read it once more in the morning.

> ex: Before the concert|A musician does not learn a new piece on the evening before. They play the difficult places slowly once more, put the clothes ready and go to bed early. Tomorrow you will play what you can already.

## Nine formulas
::note From memory: cover the right side and say it
Size of the weights || parameters × bytes. 1 billion: 2 GB in 16 bits, 1 GB in 8, half a GB in 4
Cache per token || 2 × blocks × KV heads × head size × bytes
Users on a card || (0.92 × memory − weights − 1.5 GB) ÷ (cache per token × tokens)
Highest writing speed || memory speed ÷ (weights + all caches)
Time for reading || tokens × 2 × parameters ÷ (half of the top FLOP per second)
Time of an answer || TTFT + (tokens − 1) × TPOT
Requests inside || arrivals per second × seconds inside (Little)
Price of a million tokens || dollars per hour ÷ (tokens per second × 3,600) × 1 million
Work for training || 6 × parameters × tokens
::

## The numbers of our example
::stack Llama 3.1 8B on an H100, all calculated in this course
cols: What | Number
{good} Weights in BF16 | 16.1 GB
{good} Cache | 131,072 bytes per token, 1.07 GB for 8,192 tokens
{good} Room for the cache | 56 GB, 52 chats with 8,192 tokens
{good} One user | 205 tokens per second
{good} 64 users | 102 each, 6,500 together
{good} Reading 2,000 tokens | about 0.06 seconds
{good} H100 | 80 GB, 3.35 TB per second, 989 TFLOP per second in BF16
::

If you know this one example well, you can calculate every other model from it. For example Llama 3.1 70B: about 9 times the weights and 2.5 times the cache per token.

## Which trick helps where?
::matrix + helps, ++ helps much, − costs something, empty: no big change
[ ]
cols: first word, speed per user, users per card, quality
rows: Continuous batching, Paged cache, Prefix caching, Chunked prefill, FP8 weights, 4 bit weights, FP8 cache, GQA or MLA, Speculation, Tensor parallel, Separate cards, Distillation
+:ok, −:hot, ++:ok, :dim
:dim, :dim, ++:ok, :dim
++:ok, :dim, +:ok, :dim
−:hot, +:ok, +:ok, :dim
+:ok, ++:ok, ++:ok, :dim
:dim, ++:ok, ++:ok, −:hot
:dim, +:ok, ++:ok, :dim
:dim, +:ok, ++:ok, :dim
:dim, ++:ok, −:hot, :dim
+:ok, +:ok, +:ok, :dim
+:ok, +:ok, +:ok, :dim
++:ok, ++:ok, ++:ok, −:hot
::

Every plus has a price. Tensor parallelism needs more cards, separate cards for prefill and decode need a fast network, and distillation needs weeks.

## Five drawings
Draw each of them today, once, without looking:

::steps Each one in less than a minute
A block of the transformer | attention, plus, feed-forward, plus, and "× 32" | [look](whole-model.html)
The KV cache | rows of words, only the last one is new | [look](kv-cache.html)
Prefill and decode | one wide box, then many narrow ones | [look](prefill-decode.html)
Continuous batching | three rows with boxes of different length | [look](batching.html)
A serving system | API layer, queue, scheduler, copies | [look](design-serving.html)
::

## One sentence for each big idea
::stack Say the right side, then the reason
cols: Idea | One sentence
{tcp} [Attention](query-key-value.html) | each token takes a weighted mix of the values of earlier tokens
{tcp} [KV cache](kv-cache.html) | keep keys and values, because the causal mask makes them final
{tcp} [Memory-bound](memory-bound.html) | writing waits for fetching the weights, not for calculating
{app} [Quantization](quantization.html) | fewer bits, fewer bytes to fetch
{app} [Fusion](fusion.html) | several steps in one kernel, fewer trips to the memory
{app} [Distillation](distillation.html) | a small model learns from the answers of a big one
{app} [Speculation](speculative-decoding.html) | guess with a small model, check with the big one in one pass
{good} [Batching](batching.html) | fetch the weights once, use them for everybody
{good} [Prefix cache](prefix-caching.html) | equal beginnings are read only once
{good} [Routing](autoscaling-routing.html) | send a chat where its beginning is already known
{warm} [RAG](rag.html) | look it up first, then answer with sources
::

## When you cannot think of anything
It happens to everybody. Go back to the plan from [the first lesson of this chapter](explain-it.html):

::flow The rope that you can always hold
What is it?:c@0,0 | Which problem?:p@1,0 | How, in 3 steps?:hl@2,0
Your own question back:ok@0,1 | What follows?:s@1,1 | What does it cost?:w@2,1
What is it? > Which problem?
Which problem? > How, in 3 steps?
How, in 3 steps? > What does it cost?
What does it cost? > What follows?
What follows? > Your own question back
::

And with every design or "too slow" question, ask four things first: how many requests, how long are they, which time limit, which model. You win a minute, and you look like somebody who has done this before.

## Only three days left?
Then do not read all lessons. Read these, in this order, about 20 minutes each, and say the interview box of each one out loud:

::steps The short way
Day 1: the model | [tokens](tokens.html), [query, key, value](query-key-value.html), [multi-head](multi-head.html), [the whole model](whole-model.html), [next token](next-token.html), [temperature](temperature.html)
Day 2: one card | [prefill and decode](prefill-decode.html), [KV cache](kv-cache.html), [its size](kv-cache-size.html), [memory-bound](memory-bound.html), [quantization](quantization.html), [speculation](speculative-decoding.html), [fusion](fusion.html)
Day 3: many people | [batching](batching.html), [pages](paged-attention.html), [prefix cache](prefix-caching.html), [parallel](parallel-serving.html), [the big estimate](estimate-70b.html), [design a platform](design-serving.html)
Every evening | twenty of the sixty questions: [first](questions-basics.html), [second](questions-inference.html), [third](questions-serving.html)
::

> note: In the morning|Eat something, put water on the table, paper and two pens beside it. Say the transformer in two minutes once, only to warm up your voice. Then stop reading.

!! One example that you know completely is worth more than ten that you know a little.
!! Three limits explain nearly everything: calculating, memory speed, memory size.
!! What, why, how, cost, what follows. Hold this rope when your head is empty.

?? The weights have 70 GB in 8 bits. How many parameters has the model?
70 billion.
?? 20 requests arrive per second and each stays 5 seconds. How many are inside?
100.
?? TTFT 0.5 s, TPOT 30 ms, 101 tokens. How long does it take?
0.5 + 100 × 0.03 = 3.5 seconds.
?? Which trick makes the first word faster without changing the model?
Prefix caching, if the beginning of the prompt is always the same.
?? Which four things do you ask first in a design question?
How many requests, how long they are, which time limit, and which model.
