title: Making the KV cache smaller
sum: The cache is often bigger than the model. Store it in fewer bits, throw away what nobody reads, or let blocks share it. What each trick saves, what it breaks, and what servers really offer.
words: kv cache compression quantization fp8 kv cache kivi 2-bit h2o heavy hitter snapkv eviction cross-layer attention cla cache pruning kv dtype memory concurrency calibration
---
On a busy card the [KV cache](kv-cache-size.html) takes more space than the weights: 56 GB against 16 GB in our example. If it were half as big, **twice as many users** would fit, and each step would have less to fetch. The model builders do their part with [GQA and MLA](mqa-gqa-mla.html). This page is about what **you** can do with a finished model.

> ex: Notes from a long meeting|Your notebook is full after two hours. You can write smaller (fewer bits). You can cross out what turned out to be unimportant (throw away). Or two colleagues use the same notes (share).

::flow Three ways, three factors of the formula
KV cache is too big:c@0,1 | fewer bits per number:ok@1,0 | fewer tokens:w@1,1 | fewer blocks with their own cache:s@1,2
FP8, 4 bits, KIVI:x@2,0 | H2O, SnapKV:x@2,1 | shared between neighbours:x@2,2
KV cache is too big > fewer bits per number
KV cache is too big > fewer tokens
KV cache is too big > fewer blocks with their own cache
fewer bits per number > FP8, 4 bits, KIVI
fewer tokens > H2O, SnapKV
fewer blocks with their own cache > shared between neighbours
::

## Way 1: fewer bits
The cache is normally stored in BF16, like the calculation. In [FP8](low-bit-formats.html) it needs half. This is the safest trick, and you can simply switch it on in vLLM (`kv_cache_dtype="fp8"`), better with a short [calibration](quantization-kinds.html).

::mem The same 56 GB on an H100 with Llama 3.1 8B
unit: k tokens
max: 855
bar BF16 :: 427 room for 52 users with 8,192 tokens:cool
bar FP8 :: 855 room for 104 users with 8,192 tokens:ok
::

With 4 bits it gets harder. Keys and values behave differently. A few channels of the **keys** always have very large numbers, the same ones for every token. The values do not have such giants. So the ruler must be chosen in different directions:

::matrix Keys of four tokens: channel 3 is always huge
[keys]
cols: ch 1, ch 2, ch 3, ch 4
rows: The, soup, burned, because
0.4, -1.1, 9.8:hot, 0.7
-0.9, 0.3, 11.2:hot, -0.5
1.2, 0.8, 8.9:hot, 0.1
-0.3, -0.6, 10.4:hot, 1.3
op →
[one scale per token] tight
:cool, :cool, :cool, :cool
:warm, :warm, :warm, :warm
:ok, :ok, :ok, :ok
:new, :new, :new, :new
op or
[one scale per channel] tight
:cool, :warm, :ok, :new
:cool, :warm, :ok, :new
:cool, :warm, :ok, :new
:cool, :warm, :ok, :new
note: One scale per token (a row): the giant spoils every row. One scale per channel (a column): the giants are among themselves.
::

::bars Error of the attention result with 4 bit keys (our test, 512 tokens)
One scale per token | 51% | 51.3 | hot
One scale per channel | 14% | 14.2 | good
::

The method **KIVI** (2024) uses exactly this: keys per channel, values per token. It goes down to 2 bits with a small loss in normal tasks. In practice 8 bits are common, 4 bits are used carefully, and 2 bits are research.

## Way 2: throw tokens away
Do all old tokens matter? When you look at the shares of attention, a few tokens get most of them, again and again. **H2O** (2023) calls them heavy hitters. It keeps these and the newest ones, and deletes the rest:

::cells Only 6 of 11 tokens stay (Read = how often later tokens look here)
row Text: The:hot, old, cook, in, Paris:hot, made, soup:hot, it, was:ok, very:ok, salty:ok
row Read: 90%:hot, 5%, 12%, 2%, 60%:hot, 8%, 55%:hot, 6%, new:ok, new:ok, new:ok
row Kept: The:hot, :gap, :gap, :gap, Paris:hot, :gap, soup:hot, :gap, was:ok, very:ok, salty:ok
note: The first token stays too: it is an attention sink.
::

**SnapKV** (2024) decides only once, directly after the reading: which places of the long question did the last tokens look at? It keeps only those.

> warn: What is gone is gone|"The old cook" was thrown away. If the next question is "How old was the cook?", the model cannot answer any more, and it does not say so: it invents something. So this trick is good for summaries and chats, and dangerous for contracts and code.

::curve Quality when a part of the cache is deleted (typical shape)
x: part of the cache that stays, in %
y: quality in %
xr: 5, 100
yr: 40, 102
xt: 10=10, 20=20, 40=40, 60=60, 80=80, 100=100
yt: 40=40, 60=60, 80=80, 100=100
line summaries [good]: 5 80, 10 91, 20 97, 40 99, 60 100, 100 100
line find one detail [hot]: 5 45, 10 55, 20 70, 40 85, 60 93, 80 97, 100 99
::

## Way 3: blocks share a cache
The keys and values of neighbouring blocks are often similar. In **cross-layer attention** every second block has no own keys and values and reads those of the block below. That halves the cache. But the model must be trained like that, so it is a decision of the model builder, just as with GQA.

::arch Two blocks, one cache
Block 1, makes keys and values | hl | writes the cache
KV cache of block 1 | db | stored once
Block 2, only a query | ok | reads the same cache
Next pair | x |
::

## What fits when?
::stack The tricks compared
cols: Trick | Cache becomes | Risk | Who decides
{good} FP8 cache | 1/2 | very small | you, with a switch
{warm} 4 bit cache | about 1/3.5 | small to medium, test it | you
{hot} Delete tokens | 1/5 | details are lost | you, for special tasks
{tcp} [Window](long-context.html), GQA, MLA, sharing | 1/4 to 1/50 | none for you | the builder of the model
{app} [Prefix caching](prefix-caching.html) | equal parts only once | none | you: always switch it on
{plain} [Move it out](kv-offloading.html) | stays the same, but elsewhere | slower to come back | you
::

```python
import numpy as np

rng = np.random.default_rng(3)
K = rng.normal(size=(512, 64))                       # 512 tokens, 64 channels
K[:, [3, 17, 40]] *= [8, 12, 6]                      # three channels with giants

def round4(M, axis):                                 # 4 bits: 16 steps from low to high
    low, high = M.min(axis, keepdims=True), M.max(axis, keepdims=True)
    step = (high - low) / 15
    return np.round((M - low) / step) * step + low

small = np.delete(np.arange(64), [3, 17, 40])        # look at the normal channels
for name, axis in (("per token", 1), ("per channel", 0)):
    error = np.abs(round4(K, axis) - K)[:, small].mean()
    print(name, round(error, 2))                     # per token 0.27, per channel 0.1
```

The normal channels are almost three times as exact when the giants do not share their scale.

> tip: Say it like this in an interview|"I would first turn on prefix caching, because it is free. Then an FP8 KV cache: half the memory, nearly no loss, so twice the concurrency. Below 8 bits I test on long-context tasks, with per-channel scales for keys. I avoid token eviction when details matter, because the model fails silently."

## The official words
| They say | It means |
| **Eviction (cache pruning)** | Throwing away places that are hardly looked at |
| **Lossy compression** | Smaller, but not exactly the same afterwards |
| **Cross-layer attention (CLA)** | Neighbouring blocks share one set of keys and values |

!! An FP8 cache halves the memory and lets twice as many users in, with hardly any loss.
!! Keys need one scale per channel, because some channels always carry giants.
!! Deleting tokens saves the most, but the model forgets details without telling you.

?? Why do two factors profit when the cache shrinks?
More users fit into the memory, and each step has fewer bytes to fetch.
?? What does KIVI do differently for keys and values?
Keys get a scale per channel, values a scale per token.
?? What are heavy hitters?
The few tokens that get most of the attention again and again.
?? For which task would you never delete tokens from the cache?
When single details matter: contracts, code, numbers.
?? Can you switch on cross-layer attention on your server?
No. The model must be trained with it.
