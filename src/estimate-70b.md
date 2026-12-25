title: The big estimate: a 70B model, from the first question to the bill
sum: How much memory, how fast, how many users, how many cards, how much money? One example worked out on paper in six steps, checked with code and a simulation, and the numbers you should know by heart.
words: capacity planning estimation back of the envelope 70b llama h100 how many gpus memory throughput cost interview calculation tokens per second peak traffic qps sizing exercise machine time per request storage numbers to know
---
"We want to offer a chat with Llama 3.1 70B. Three million questions a day. What do we need?" Such a question comes in nearly every interview for this work. Nobody expects the exact answer. They want to see that you ask back, go step by step with round numbers, and know **which number decides**.

> ex: Soup for a festival|How much soup for 3,000 guests? Guests times bowls, divided by the size of a pot. How long is one pot on the stove? So how many stoves? What does the gas cost? Nobody asks for the exact number of carrots. But if you forget the stoves, 3,000 people are hungry.

::steps The way through, and what will come out
Traffic | questions per day become questions per second | 104 per second
Weights | does the model fit, and on how many cards? | 70 GB, two cards
Cache | how many chats at the same time? | 97 on two cards
Speed | reading and writing | 27 tokens per second
Cards | machine time of one question × traffic | 56 cards
Money | cards × hours × price | 121,000 dollars a month
::

## Ask first
::stack Four questions back, and the answers of this example
cols: Your question | Answer
{plain} How many, and when? | 3 million a day, in the evening three times the average
{plain} How long? | 2,000 tokens in, 300 out. The first 1,500 are always the same rules
{plain} How fast must it feel? | first word within 1 second, then at least 20 tokens per second
{plain} Which model? | Llama 3.1 70B, [8 bits](quantization.html) are fine
::

If you only hear "words" or "pages": one token is about 4 characters or three quarters of an English word.

## Step 1: traffic
::note From a day to a second
3,000,000 ÷ 86,400 || about 35 questions per second on average
× 3 || about 104 per second in the evening
× 2,000 || 208,000 tokens per second to read
× 300 || 31,000 tokens per second to write
::

## Step 2: the weights
70 billion numbers with 1 byte are 70 GB. A card has 80 GB, of which the server uses 92%. That leaves 3 GB for all chats together. Not enough, so two cards:

::mem What is left for the cache?
unit: GB
max: 160
bar 16 bits, 2 cards :: 141.1 weights:cool; 3.1 cache:hot; 15.8 rest:gap
bar 8 bits, 2 cards :: 70.6 weights:cool; 73.6 cache:ok; 15.8 rest:gap
bar 4 bits, 1 card :: 39.7 weights:cool; 32.4 cache:ok; 7.9 rest:gap
::

## Step 3: the cache
::note How many chats fit?
2 × 80 blocks × 8 KV heads × 128 × 2 bytes || 327,680 bytes per token, about 0.33 MB
× 2,300 tokens || 0.754 GB per chat
73.6 GB ÷ 0.754 GB || 97 chats at the same time
::

## Step 4: the speed
**Reading** is limited by calculating: 2 FLOP for each parameter and token. 2,000 tokens × 141 billion = 282 trillion FLOP. Two H100 reach in real life about half of their top speed, together 1,000 trillion per second. So about **0.29 seconds**.

**Writing** is limited by [fetching](memory-bound.html). For every step the cards read all weights and the caches of all chats:

::lanes One step on two cards, with 1 chat and with 97 chats
x: 0, 10 ms, 20 ms, 30 ms, 40 ms
lane 1 chat :: 0-1.06 fetch:cool; 1.06-1.3 talk:warm
lane 97 chats :: 0-2.07 fetch weights and caches:cool; 2.07-3.46 calculate:hot; 3.46-3.7 talk:warm
::

("Talk" is the [exchange between the two cards](parallel-serving.html).) One lonely user gets 1 ÷ 13 ms = 77 tokens per second. With 97 chats a step needs 37 ms: each user gets **27 tokens per second**, all together about 2,600.

## Step 5: how many cards?
Here is a trick that makes everything simple. Ask: **how much machine time does one question cost?**

::bars Machine time of one question on two cards
Read 2,000 tokens | 285 ms | 285 | hot
Write 300 tokens (300 ÷ 2,623) | 114 ms | 114 | warm
Read only the 500 new tokens | 71 ms | 71 | good
::

::note With and without the prefix cache
285 + 114 = 399 ms || a pair of cards does 2.5 questions per second
× 70% = 1.75 || never plan with a full machine: [the queue explodes](latency-or-throughput.html)
104 ÷ 1.75 || 60 pairs = 120 cards
71 + 114 = 185 ms || with [stored beginnings](prefix-caching.html): 5.4 per second, with 70% about 3.8
104 ÷ 3.8 || 28 pairs = 56 cards
::

So the most important number of this example is not the memory. It is the reading. The prefix cache saves more than half of the cards.

Is a calculation on paper good enough? A small simulation of such a pair, with questions at random moments, gives the same picture:

::curve One pair of cards: how long does a token take? (prefix cache on)
x: questions per second
y: ms per token
xr: 0, 6
yr: 0, 100
xt: 0=0, 1=1, 2=2, 3=3, 4=4, 5=5, 6=6
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line time per token [hot]: 1 15.4, 2 19, 3 24.3, 3.75 30.9, 4 33.8, 4.5 41.7, 5 54.4, 5.25 64.1, 5.5 78.9, 5.9 100
mark 3.75 30.9 al: 70%, our plan
mark 5.25 64.1 al: nearly full
::

At 3.75 questions per second 95% of the users see the first word within 0.35 seconds. Above 5.5 the queue grows without end. On paper we said 5.4.

## Step 6: the bill
::bars Dollars per month (3 dollars per card and hour)
Without prefix cache, 120 cards | 259,000 | 259 | hot
With prefix cache, 56 cards | 121,000 | 121 | warm
Answers of 200 tokens, 44 cards | 95,000 | 95 | warm
Half of the cards off for 16 hours | 63,000 | 63 | good
::

121,000 dollars for 90 million questions are 0.13 cents per question. Now compare with the price of a [bought API](cost-per-token.html), and with a smaller model.

## All steps as code
```python
import math
CARD, FETCH, CALC = 80e9, 3.35e12, 989e12 / 2          # H100: memory, bytes/s, real FLOP/s

def estimate(params, kv, cards, read, known, write, per_day):
    room = cards * CARD * 0.92 - params - 3e9          # 8 bits: one byte per parameter
    chats = int(room / (kv * (read + write)))
    data = params + chats * kv * (read + write / 2)    # weights and the caches of all chats
    step = data / (cards * FETCH) + chats * 2 * params / (cards * CALC) + 0.0024
    seconds = (read - known) * 2 * params / (cards * CALC) + write * step / chats
    peak = per_day / 86400 * 3
    pairs = math.ceil(peak * seconds / 0.7)            # plan with 70%, not with 100%
    return chats, round(1 / step), round(seconds, 2), pairs * cards

print(estimate(70.6e9, 327680, 2, 2000, 0, 300, 3e6))      # (97, 27, 0.4, 120)
print(estimate(70.6e9, 327680, 2, 2000, 1500, 300, 3e6))   # (97, 27, 0.19, 56)
```

## What you say at the end
- **The weakest number** is "half of the top speed". Before buying anything: [measure](benchmarking.html).
- **Missing**: spare machines for a failure, a second region, and a few users with very long texts, who change everything.
- **Storage** is no problem: 3 million × 2,300 tokens × 4 bytes are 28 GB of text per day, 10 TB per year.

::stack Numbers to know by heart
cols: What | Number
{good} 1 billion parameters | 2 GB in 16 bits, 1 GB in 8 bits, half a GB in 4 bits
{good} KV cache, Llama 3.1 | 8B: 0.13 MB per token. 70B: 0.33 MB per token
{good} Work for one token | 2 FLOP per parameter
{good} H100 | 80 GB, 3.35 TB per second, about 500 trillion FLOP per second in real life
{good} A day | 86,400 seconds. In your head: 100,000
{good} A machine | plan with 70% of its limit
::

> tip: Say it like this in an interview|"Three million a day is 35 per second, about 100 at peak. In FP8 the weights are 70 gigabytes, so I take two H100s and have about 73 gigabytes for the cache, that is 97 chats of 2,300 tokens. Prefill is compute-bound, 0.29 seconds. Decode is memory-bound, about 27 tokens per second per user in a full batch. One request costs 0.4 GPU-pair seconds, or 0.19 with prefix caching. At 70% load that means 56 cards, about 120,000 dollars a month. The most sensitive assumption is real compute efficiency, so I would benchmark it first."

## The official words
| They say | It means |
| **Back-of-the-envelope estimate** | A quick calculation with round numbers |
| **Capacity planning** | How many machines for how many people? |
| **Queries per second (QPS)** | Questions per second |
| **Headroom** | The 30% that you leave free |
| **Peak factor** | The busy hour divided by the average, here 3 |

!! Six steps: traffic, weights, cache, speed, cards, money. Say each assumption out loud.
!! Machine time per question × questions per second = machines. Then plan with 70% load.
!! Look for the number that decides. Here it is reading, so the prefix cache saves half of the cards.

?? Why do two cards with 16 bits not work for this model?
The weights need 141 of 147 usable GB. Only 3 GB stay for the cache, that is about 4 chats.
?? One question costs 0.2 seconds of machine time, and 50 come per second. How many machines at 70% load?
50 × 0.2 = 10 full machines, divided by 0.7 = 14.3, so 15.
?? Llama 3.1 8B in 16 bits on a card with 24 GB. How many tokens fit into the cache?
22.1 usable − 16.1 weights − 1 work = 5 GB. Divided by 131,072 bytes: about 38,000 tokens.
?? Why not plan with 100% load?
Questions come at random moments. Near 100% the waiting line grows without end.
?? Which part of the bill does the prefix cache lower?
The reading. The writing costs the same as before.
