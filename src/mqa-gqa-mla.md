title: MQA, GQA and MLA: heads that share their notes
sum: The KV cache is the bottleneck, so model builders let several heads use the same keys and values, or store them in a compressed form. Four designs, side by side with real numbers.
words: mqa gqa mla mha multi-query attention grouped-query attention multi-head latent attention kv heads num_key_value_heads deepseek compression kv cache memory bandwidth latent low rank shared keys values
---
Llama 3.1 8B has 32 query heads, but only 8 key and value heads. Why this strange difference? Because the [KV cache](kv-cache-size.html) stores keys and values, but no queries. Fewer keys and values mean a smaller cache, more users and faster writing. This page shows the four designs that you meet in the config files.

> ex: Readers in a library|32 people look for different things in the same library. They do not need 32 catalogues. One catalogue for every four people is enough: each still asks their own question, only the cards in the drawer are shared.

## From one catalogue each to one for all
::cells 8 query heads and who shares keys and values (same letter = same copy)
row Query heads: Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8
row MHA: A:cool, B:cool, C:cool, D:cool, E:cool, F:cool, G:cool, H:cool
row GQA: A:ok, A:ok, A:ok, A:ok, B:ok, B:ok, B:ok, B:ok
row MQA: A:hot, A:hot, A:hot, A:hot, A:hot, A:hot, A:hot, A:hot
note: MHA stores 8 copies, GQA 2, MQA 1.
::

- **MHA** (multi-head attention, 2017): every head has its own keys and values. The best quality, the largest cache.
- **MQA** (multi-query attention, 2019): **one** set of keys and values for all heads. The smallest cache, but the quality suffers a bit.
- **GQA** (grouped-query attention, 2023): the middle. Groups of heads share one set. Nearly the quality of MHA, nearly the speed of MQA. The most common choice today.

::bars Bytes per token if Llama 3.1 8B were built in different ways
MHA, 32 KV heads | 524,288 | 524288 | hot
GQA, 8 KV heads (the real model) | 131,072 | 131072 | good
MQA, 1 KV head | 16,384 | 16384 | good
::

## What it means on a card
[56 GB are free](gpu-memory.html) for the cache on our H100. With chats of 8,192 tokens:

::bars Users at the same time
MHA | 13 | 13 | hot
GQA with 8 KV heads | 52 | 52 | good
MQA | 417 | 417 | good
::

And it is not only about space. In every step [the whole cache must be fetched](memory-bound.html). With 52 users and 8,192 tokens each these are 56 GB per step, more than three times the weights. With MHA it would be four times as much per user. So GQA makes writing **faster**, too.

## How do four heads work with one set of keys?
Each head still has its own query, so each head still looks for something else. Only the headlines and contents are the same for the group:

::matrix Two query heads, one shared set of keys: different questions, different shares
[queries]
rows: head 1, head 2
2, 0
0, 2
op × keys
[shared keys]
rows: The, soup, burned
0:cool, 1:cool
2:cool, 1:cool
1:cool, 2:cool
op →
[shares in %] heat max=100
cols: The, soup, burned
rows: head 1, head 2
5, 77, 19
16, 16, 67
note: Head 1 looks at "soup", head 2 at "burned", although both read the same cards.
::

```python
import numpy as np

def gqa(Q, K, V, group):                      # Q: heads × tokens × size
    K = np.repeat(K, group, axis=0)           # every group uses the same keys ...
    V = np.repeat(V, group, axis=0)           # ... and the same values
    s = Q @ K.transpose(0, 2, 1) / np.sqrt(Q.shape[-1])
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True) @ V

rng = np.random.default_rng(0)
Q = rng.normal(size=(32, 10, 128))            # 32 query heads, 10 tokens
K, V = rng.normal(size=(2, 8, 10, 128))       # only 8 heads are stored
print(gqa(Q, K, V, 4).shape, K.nbytes + V.nbytes, 4 * (K.nbytes + V.nbytes))
# (32, 10, 128) 163840 655360
```

`np.repeat` is only for understanding. Real programs do not copy: they let several heads read the same place.

## MLA: do not share, compress
DeepSeek went another way in 2024. In **MLA** (multi-head latent attention) every token stores **one short vector**. All keys and values of all heads are made from it when they are needed.

::flow Store the short form, build the long form when needed
x, 7,168 numbers:c@0,0 | squeeze:s@1,0 | short vector, 576 numbers:db@2,0
attention with 128 heads:hl@1,1 | keys and values, 32,768 numbers:p@2,1
x, 7,168 numbers > squeeze
squeeze > short vector, 576 numbers: save only this
short vector, 576 numbers > keys and values, 32,768 numbers: unfold
keys and values, 32,768 numbers > attention with 128 heads
::

This is the [low rank](pruning-low-rank.html) idea: a big table is replaced by two thin ones with a narrow place in the middle. And you store what is in the narrow place.

::bars Bytes per token of DeepSeek-V3 with 61 blocks, if it were built with ...
MHA, 128 KV heads | 3,997,696 | 3997696 | hot
GQA, 8 KV heads | 249,856 | 249856 | warm
MLA (the real model) | 70,272 | 70272 | good
::

57 times smaller than MHA. In its paper DeepSeek reports that MLA was even slightly **better** in quality than MHA, while GQA and MQA were worse.

**A clever detail.** Unfolding in every step would cost time. But "unfold, then multiply with the query" is two multiplications in a row. You can fold the first one into the query: then the query is compared directly with the short vectors. **Another detail**: [RoPE](rope.html) turns the keys and would disturb this trick. So 64 of the 576 numbers are kept separately only for the position.

## Who uses what?
::stack Attention in well-known models (from their config files)
cols: Design | Models | Heads for Q / KV
{plain} MHA | GPT-2, Llama 2 7B | 12 / 12, 32 / 32
{hot} MQA | PaLM, Falcon 7B, Gemma 2B (first version) | all / 1
{good} GQA | Llama 3.1, Qwen3, Mistral, gpt-oss | 32 / 8 in Llama 3.1 8B
{tcp} MLA | DeepSeek-V3, Kimi K2, GLM-5 | 576 numbers instead of heads
::

::stack Good and bad
cols: Design | Good | Bad
{plain} MHA | best quality, simple | huge cache
{hot} MQA | smallest cache of the simple designs | quality falls a bit
{good} GQA | a good middle, simple to build | the group size is a guess at the beginning
{tcp} MLA | very small cache with full quality | complicated, more calculating per token
::

> warn: You cannot switch it on later|The number of KV heads is built into the weights. You choose a **model** with GQA or MLA, you do not set it on your server. (A trained MHA model can be changed into GQA with about 5% of the original training work.)

> tip: Say it like this in an interview|"The KV cache is proportional to the number of KV heads. MQA shares one KV head among all query heads, GQA uses a few groups. That reduces memory and also the bytes read per decode step. MLA stores one low-rank latent vector per token and projects keys and values from it, so it gets a smaller cache than GQA without giving up separate heads."

## The official words
| They say | It means |
| **num_key_value_heads** | The config file tells the kind: 32, 8 or 1 |
| **Low-rank compression** | A long vector is squeezed through a short one |
| **Memory bandwidth** | Bytes per second. A smaller cache is also fetched faster |

!! Queries are never cached, so you can have many query heads and few KV heads.
!! GQA lets groups of query heads share one key and value head: 4 times less cache in Llama 3.1 8B.
!! MLA stores one short vector per token (576 numbers in DeepSeek-V3) and makes all keys and values from it.

?? A model has 64 query heads and 8 KV heads. How many query heads share one KV head?
Eight.
?? Why does a smaller cache also make decoding faster?
The cache of every user must be read from the memory in each step.
?? What is stored in MLA instead of keys and values?
A short compressed vector, from which keys and values of all heads are calculated.
?? Can you turn a Llama 3.1 model into MLA with a server setting?
No. It is a part of the trained weights.
?? What is the weak point of MQA?
All heads must use the same keys and values, which costs a bit of quality.
