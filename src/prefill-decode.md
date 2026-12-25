title: Prefill and decode: the two halves of every answer
sum: Reading your question and writing the answer are two very different kinds of work for the graphics card. This one difference explains nearly everything in the next chapters.
words: prefill decode phases inference prompt processing generation compute bound memory bound time to first token ttft tpot autoregressive forward pass parallel sequential
---
You send a question with 2,000 tokens and get an answer with 300 tokens. What does the card do in between? It does two jobs, one after the other. First it **reads** the whole question. That phase is called **prefill**. Then it **writes** the answer, one token after the other. That phase is called **decode**.

> ex: A full bus and an empty bus|A bus drives from the village to the town. If 60 people get in, one trip is enough for all. If only one person is ready each time, the driver needs 60 trips, and each trip costs the same petrol. Prefill is the full bus. Decode is the bus with one passenger.

## Phase 1: read everything at once
The question is already complete. So all 2,000 tokens can go through the model **together**, in a single pass. The [causal mask](causal-mask.html) makes sure that no token looks to the right, but the calculation for all of them runs at the same time. At the end, the last row gives the scores for the first token of the answer.

## Phase 2: write one by one
The second token of the answer depends on the first one. So nobody can calculate it earlier. Each new token needs **its own pass** through all 32 blocks. For 300 tokens that makes 1 pass in prefill and 299 passes in decode.

::flow One answer: one big pass, then many small ones
2,000 tokens:c@0,0 | Prefill, 1 pass:hl@1,0 | first token:ok@2,0
KV cache:db@1,1 | next token:ok@2,1
Decode, 299 passes:s@1,2
2,000 tokens > Prefill, 1 pass
Prefill, 1 pass > first token
Prefill, 1 pass > KV cache: fills
KV cache <> Decode, 299 passes: read, add
Decode, 299 passes > next token
first token > next token
::

::tokens What each pass gets, and what it gives back
row Pass 1 gets: The| capital| of| France| is
row Pass 1 gives:  Paris{hot}
row Pass 2 gets:  Paris
row Pass 2 gives: ,{hot}
row Pass 3 gets: ,
row Pass 3 gives:  a{hot}
note: The first token of the answer comes out of the reading. Only from the second token on we speak of decode.
::

Between the two phases stands a memory, the [KV cache](kv-cache.html). Prefill fills it with what the model understood of your question (that is where the name comes from: the cache is filled **before** the writing). Decode reads it in every step and adds one row.

::matrix What goes through the model in one pass
[prefill: all tokens] tight
cols: 1, 2, ..., 4096
rows: The, capital, of, France, is
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
op then
[decode: one token] tight
cols: 1, 2, ..., 4096
rows: Paris
:hot, :hot, :hot, :hot
op then
[decode: one token] tight
cols: 1, 2, ..., 4096
rows: comma
:hot, :hot, :hot, :hot
note: Every row meets the same 16 GB of weights. In prefill many rows share the trip, in decode one row pays for it alone.
::

## Why this matters for the card
For every pass the card must fetch **all weights** from its memory. For Llama 3.1 8B that is 16 GB, and on an H100 it takes about 4.8 milliseconds. Then it calculates.

- **Prefill** with 2,000 tokens: fetching takes 4.8 ms, calculating about 60 ms. The calculating units are busy. The work is **limited by calculating** (compute-bound).
- **Decode** for one user: fetching takes 4.8 ms, calculating 0.02 ms. The units wait nearly all the time. The work is **limited by the memory** (memory-bound).

[The lesson about this limit](memory-bound.html) shows the calculation step by step.

::stack Two kinds of work
cols: | Prefill (reading) | Decode (writing)
{plain} Tokens per pass | all tokens of the question | 1 for each user
{plain} Number of passes | 1 (or a few) | one for each new token
{plain} Speed per user | about 33,000 tokens a second | about 100 tokens a second
{warm} Limited by | calculating | memory speed
{app} The user feels | the wait for the first word | how fast the text flows
{good} What helps | less text, [prefix caching](prefix-caching.html), more calculating power | [batching](batching.html), [fewer bits](quantization.html), faster memory
::

The speeds are estimates for an 8B model on one H100: prefill at half of the top speed of the card, decode with 10 milliseconds per token, a usual value when many users share the card. Very long texts are read more slowly, because [attention](attention-idea.html) compares every token with all the tokens before it.

## Where the time goes
Which phase is more important depends on the request. Three examples with the speeds from above:

::bars Seconds of reading and writing
Chat, reads 500 | 0.02 s | 0.02 | hot
Chat, writes 300 | 3.0 s | 2.99 | good
Long document, reads 20,000 | 0.8 s | 0.82 | hot
Long document, writes 200 | 2.0 s | 1.99 | good
Agent, reads 100,000 | 8.3 s | 8.33 | hot
Agent, writes 50 | 0.5 s | 0.49 | good
::

In a chat nearly all time is decode. An agent is the opposite: in each step it reads a huge history again and writes only a short command. There prefill is the problem.

```python
def answer_time(n_in, n_out, step=0.010, speed=494.5e12):   # half of 989 TFLOPS
    work = 15.0e9 * n_in                       # every token meets the weights
    work += 524_288 * n_in ** 2 / 2            # and is compared with all tokens before it
    first = work / speed                       # prefill
    return round(first, 2), round(first + (n_out - 1) * step, 2)   # first word, last word

print(answer_time(500, 300))                   # (0.02, 3.01)
print(answer_time(20_000, 200))                # (0.82, 2.81)
print(answer_time(100_000, 50))                # (8.33, 8.82)
```

## Two numbers for two phases
::lanes What the user sees
x: 0, 0.2 s, 0.4 s, 0.6 s, 0.8 s, 1 s
lane Server :: 0-0.5 queue:dim; 0.5-1.6 prefill:hot; 1.6-2.3 t2:ok; 2.3-3 t3:ok; 3-3.7 t4:ok; 3.7-4.4 t5:ok
mark 1.6: first token
::

- **TTFT**, time to first token: waiting in the queue plus prefill.
- **TPOT**, time per output token: the length of one decode step.

(The steps are drawn wider than they are.) You find both again in [the lesson about latency](latency-measures.html).

## They disturb each other
Many users share a card. Suppose Anna, Ben and Cara are in the middle of their answers, and Dev sends a document with 20,000 tokens. If the card reads it in one go, it is busy for 0.8 seconds. In this time the text of the other three **freezes**.

::lanes A long question stops everybody
x: 0, 0.2 s, 0.4 s, 0.6 s, 0.8 s, 1 s, 1.2 s
lane Anna, Ben, Cara :: 0-1 text flows:ok; 1-5 nothing happens:hot; 5-6 text flows:ok
lane Dev :: 1-5 reading 20,000 tokens:warm; 5-6 text flows:ok
::

There are two famous answers. You can cut the reading into small pieces and mix them with the writing: [chunked prefill](chunked-prefill.html). Or you can use different cards for the two phases: [disaggregation](disaggregation.html).

> tip: Say it like this in an interview|"Every request has two phases. Prefill processes the whole prompt in one parallel pass, is limited by compute and decides the time to first token. Decode produces one token per pass, is limited by memory bandwidth and decides the time per token. Most optimisations help only one of the two, so I first ask which phase hurts."

## The official words
| They say | It means |
| **Prompt processing** | Another name for prefill |
| **Generation phase** | Another name for decode |
| **Forward pass** | Once through all blocks of the model |
| **Autoregressive** | Each token needs the one before it, so the passes cannot run side by side |

!! Prefill reads the whole prompt in one parallel pass, decode writes one token per pass.
!! Prefill is limited by calculating and decides the time to first token. Decode is limited by memory speed and decides the time per token.
!! Before you optimise, ask which phase hurts: long inputs mean prefill, long outputs mean decode.

?? Why can prefill work on all tokens at the same time?
Because the whole question is known already. No token must wait for another one to be written.
?? Why can decode not do the same?
Each new token depends on the one before, which does not exist yet.
?? Which phase decides the time to first token?
Prefill, plus the time in the queue. The last row of prefill gives the first token.
?? An agent reads 100,000 tokens and writes 50. Where is the time?
In prefill. Caching the part that stays the same helps most.
?? Why do the texts of other users sometimes freeze?
A long prefill keeps the card busy, and their decode steps must wait.
