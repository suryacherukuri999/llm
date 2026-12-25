title: Memory bound: why writing waits for the memory
sum: A card that can do 989 trillion calculations per second is 99.7% idle while it writes for one user. Understand this one page, and most optimisations explain themselves.
words: memory bound compute bound roofline bandwidth arithmetic intensity flops per byte hbm decode bottleneck gpu utilization matrix vector multiplication tokens per second upper limit memory bandwidth
---
An H100 costs as much as a car and can do 989 trillion calculations per second. If you use it to write a text for one user, it calculates for 0.015 milliseconds and then waits for 4.8 milliseconds. Why? And what can we do? This page is the key to the [next three chapters](quantization.html).

> ex: A cook and a cellar|A cook can cut a carrot in one second. But each carrot lies alone in the cellar, and the way down and up takes five minutes. A faster cook does not help at all. A faster lift does. Or you bring a whole crate in one trip and cook for 100 guests.

## The bill for one token
For each new token the card must do two things:

- **Fetch**: all weights must come from the memory (HBM) to the calculating units. Llama 3.1 8B: 16.06 GB. The memory of an H100 delivers 3,350 GB per second. That takes **4.8 ms**.
- **Calculate**: each weight is used for one multiplication and one addition. About 15 billion operations. The card can do 989,000 billion per second. That takes **0.015 ms**.

::flow The weights must travel for every single token
Memory, 80 GB:db@0,0 | Calculating units:hl@1,0 | one token:ok@2,0
Memory, 80 GB > Calculating units: 16 GB, 4.8 ms
Calculating units > one token: 0.015 ms
::

Both run at the same time, and the slower one decides. So one token needs at least 4.8 ms, and one user can never get more than about **209 tokens per second** (1 / 0.0048), whatever tricks the software does with the calculation.

> note: Can the weights not stay near the units?|The card has fast storage on the chip, but only about 50 MB. The model has 16,000 MB. So nearly everything must be fetched again in every pass.

## Reading a question is different
In [prefill](prefill-decode.html) 2,000 tokens go through in one pass. The weights are fetched **once** and used 2,000 times.

::lanes One pass: 1 token against 2,000 tokens
x: 0, 10 ms, 20 ms, 30 ms
lane 1 token, fetch :: 0-0.5 :hot
lane 2,000 tokens, fetch :: 0-0.5 :warm
lane 2,000 tokens, calculate :: 0-3 30 ms of real work:ok
::

::matrix The same weights, used once or many times
[weights] tight
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
op ×
[1 token] tight
:hot
:hot
:hot
:hot
op or
[weights] tight
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
op ×
[6 tokens] tight
:ok, :ok, :ok, :ok, :ok, :ok
:ok, :ok, :ok, :ok, :ok, :ok
:ok, :ok, :ok, :ok, :ok, :ok
:ok, :ok, :ok, :ok, :ok, :ok
note: Left: matrix × vector. Every weight works once per trip. Right: matrix × matrix. Every weight works six times per trip.
::

## The roofline: one picture for everything
Count how many operations you do **per byte that you fetch**. Few operations per byte: the memory is the limit. Many: the calculating units are the limit. The point where it changes is a property of the card:

989 trillion operations / 3.35 trillion bytes = **295 operations per byte** for an H100.

::curve The roof of an H100
x: operations per fetched byte
y: speed in trillion operations per second
xlog
ylog
xr: 0.5, 5000
yr: 1, 3000
xt: 1=1, 10=10, 100=100, 1000=1000
yt: 1=1, 10=10, 100=100, 989=989
line limit [dim]: 0.5 1.675, 295.2 989, 5000 989
mark 1 3.35 br: write for 1 user: 0.3%
mark 32 107.2 al: 32 users: 11%
mark 2000 989 a: read 2,000 tokens
::

The line looks like a roof. On the slope you are **memory-bound**: a faster chip does not help, only more work per byte. On the flat part you are **compute-bound**. Writing for one user does about 1 operation per byte: 2 operations for each weight of 2 bytes. So it reaches 0.3% of the possible speed.

## The way out: many users at once
If 32 users write at the same time, one trip of the weights serves all 32. This is [batching](batching.html), the most important trick of all.

But each user also has a KV cache, and that must be **fetched too**, in every step. With 2,000 tokens it is 0.26 GB per user:

::curve One step for many users (2,000 tokens each, 8B model, H100)
x: users
y: milliseconds
xr: 0, 200
yr: 0, 25
xt: 1=1, 50=50, 100=100, 150=150, 200=200
yt: 0=0, 5=5, 10=10, 15=15, 20=20
line fetch [hot]: 1 4.87, 32 7.3, 64 9.8, 100 12.6, 128 14.8, 200 20.4
line calculate [good]: 1 0.02, 32 0.52, 64 1.04, 100 1.62, 128 2.08, 200 3.25
mark 1 4.87 br: only the weights
mark 200 20.4 al: weights + 200 caches
::

Two lessons are hidden in this picture:

1. From 1 to 200 users the step gets 4 times longer, but 200 times more tokens come out: from 205 to 9,800 tokens per second for the whole card.
2. Even with 200 users **fetching stays the limit**, because the caches must be read as well. As soon as a text has more than about 400 tokens, reading its cache takes longer than calculating its next token.

```python
def step_ms(users, context, weights=16.06e9, kv=131_072,
            memory=3.35e12, calc=989e12):
    fetch = (weights + users * context * kv) / memory
    work = users * (15.0e9 + 524_288 * context) / calc   # blocks + looking at the cache
    return round(1000 * fetch, 2), round(1000 * work, 2)

for users in (1, 32, 200):
    print(users, step_ms(users, 2000))   # (4.87, 0.02)  (7.3, 0.52)  (20.44, 3.25)
```

## A rule of thumb for every device
**Tokens per second for one user ≤ memory speed / size of the weights.**

::bars Upper limit for one user with Llama 3.1 8B (tokens per second)
Normal PC (90 GB/s), 4 bits | 18 | 18 | hot
Laptop M4 Max (546 GB/s), 4 bits | 111 | 111 | warm
RTX 4090 (1,008 GB/s), 4 bits | 206 | 206
H100 (3,350 GB/s), BF16 | 209 | 209
H200 (4,800 GB/s), BF16 | 299 | 299
GPU of a GB200 (8,000 GB/s), BF16 | 498 | 498 | good
::

Look at lines 3 and 4: a gaming card with 4 bit weights has the same limit as an H100 with 16 bit weights. **Fewer bits mean fewer bytes to fetch.** In practice you reach 60 to 80 percent of these values.

::stack Which trick helps against which limit?
cols: Trick | Against the memory limit (writing) | Against the calculating limit (reading)
{good} [Batching](batching.html) | yes, very much | no, it is full already
{good} [Fewer bits](quantization.html) | yes: half the bytes, double speed | only with units that calculate in fewer bits
{good} [Speculative decoding](speculative-decoding.html) | yes: several tokens per trip | no
{warm} [Prefix caching](prefix-caching.html) | no | yes: less to read
{warm} More calculating power | no | yes
{tcp} Faster memory (H100 to H200) | yes | hardly
::

> warn: "GPU utilisation 100%" proves nothing|`nvidia-smi` shows 100% as soon as **something** runs on the card. Our card that waits 99.7% of the time shows 100% too. Look at tokens per second instead.

## The official words
| They say | It means |
| **Memory bandwidth** | How many bytes the memory delivers per second |
| **Arithmetic intensity** | Calculations per byte that is fetched |
| **Bottleneck** | The slowest part. It decides the speed |
| **FLOPS** | Calculations per second |
| **Utilization** | The share of the power that is really used |

!! For each token all weights must be fetched from memory. That takes 300 times longer than the calculation, so decode is memory-bound.
!! Upper limit for one user: memory speed divided by the size of the weights.
!! Batching, fewer bits and speculative decoding all do the same: more work per fetched byte.

?? How long does one token of an 8B model in BF16 take at least on an H100?
16 GB / 3,350 GB per second = 4.8 ms.
?? What does the number 295 mean for an H100?
Below 295 operations per byte the memory is the limit, above it the calculating units.
?? Why is prefill not limited by memory?
The weights are fetched once and used for thousands of tokens.
?? A new card calculates twice as fast but has the same memory speed. What do you win?
Faster reading of long prompts, but hardly faster writing.
?? Why does decode often stay memory-bound even in big batches?
Each user has a KV cache that must be read in every step.
