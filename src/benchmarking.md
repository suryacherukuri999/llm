title: Benchmarks: how to measure without fooling yourself
sum: "Ten times faster!" Compared with what, with how many users, with which texts? How to test a server honestly, why the way of asking changes the result, and how to read the numbers of others.
words: benchmark load testing guidellm vllm bench serve genai-perf aiperf mlperf goodput slo closed loop open loop coordinated omission p99 warm cache request rate concurrency
---
You will compare engines, cards and settings. And you will read many tables that promise wonders. A benchmark is only worth something if it asks the same thing that your users ask. This page shows how, with a simulated server and all the classic traps.

> ex: The car advert|"Uses only 3 litres!" It was measured downhill, without passengers, with the wind from behind. Nobody lied. But your way to work looks different.

## Write down the conditions first
::note A result without these lines means nothing
Model and format || Llama 3.1 8B, BF16
Hardware || one H100 with 80 GB
Engine and settings || vLLM, version, budget per step, prefix caching on or off
Texts || 2,000 tokens in, 300 out, with different lengths
How people ask || 7 requests per second, at random moments
Limits || first token below 0.5 s, then below 30 ms per token
::

## The most important picture
Send more and more requests per second and look at the waiting time. We did it with a simulated H100, 3,000 requests for each point:

::curve p95 of the time to the first token
x: requests per second
y: seconds
xr: 0, 10
yr: 0, 2
xt: 0=0, 2=2, 4=4, 6=6, 8=8, 10=10
yt: 0=0, 0.5=0.5, 1=1, 1.5=1.5, 2=2
line first token [hot]: 1 0.16, 2 0.18, 3 0.2, 4 0.22, 5 0.25, 6 0.28, 7 0.33, 8 0.43, 8.5 0.53, 9 0.83, 9.12 2
band 0 7 [good]: the limits hold
::

Everything is calm for a long time. Then it breaks within one step: at 10 requests per second the p95 is 19 **seconds**, and the line grows for ever. One measured point tells you nothing. You need the whole curve to know how far you are from the edge.

::stack The same server at four points
cols: Requests per second | Tokens per second | First token, p95 | Within both limits
{good} 4 | 1,195 | 0.22 s | 100%
{good} 7 | 2,071 | 0.33 s | 98%
{warm} 8 | 2,354 | 0.43 s | 74%
{hot} 10 | 2,695 | 19 s | 0%
::

If you look only at "tokens per second", the last line is the best. For the users it is a catastrophe. The honest number is the **goodput**: this server can do **7** requests per second.

## Two ways to ask
**Closed**: a fixed number of test clients. Each one asks, waits for the answer, asks again. **Open**: requests come at certain moments, whether the server is ready or not. Real people are open: they do not know that your server is busy.

::lanes The server hangs for 5 seconds. Who notices it?
x: 0, 5 s, 10 s, 15 s, 20 s
lane Server :: 0-2 works:ok; 2-3 hangs:hot; 3-4 works:ok
lane Closed: 1 client :: 0-2 many quick answers:ok; 2-3 one waits:hot; 3-4 quick:ok
lane Open: 5 per second :: 0-2 quick:ok; 2-3 25 people wait:hot; 3-4 the line gets shorter:warm
::

```python
def finish(sent, free, work=0.1):                 # when is this request answered?
    start = max(sent, free)
    if 10 <= start < 15:                          # the server hangs for 5 seconds
        start = 15
    return start + work

def closed():                                     # one client: ask, wait, ask again
    now, waits = 0, []
    while now < 30:
        end = finish(now, now)
        waits.append(end - now)
        now = end
    return waits

def open_(per_second=5):                          # people come when they want
    free, waits = 0, []
    for i in range(30 * per_second):
        sent = i / per_second
        free = finish(sent, free)
        waits.append(free - sent)
    return waits

for name, w in (("closed", closed()), ("open", open_())):
    w.sort()
    print(name, len(w), "average", round(sum(w) / len(w), 2), "p99", round(w[int(0.99 * len(w))], 2))
# closed 251 average 0.12 p99 0.1
# open 150 average 0.95 p99 5.0
```

The same server, the same accident. The closed test reports a p99 of 0.1 seconds, because its client was polite and stopped asking. The open one says 5 seconds, and that is what people felt.

## Classic traps
::stack How results get too good
cols: Trap | Better
{hot} The same prompts again and again: [the cache](prefix-caching.html) answers | new texts, or report the hit rate
{hot} All texts have the same length | real lengths, very different ones
{warm} The first minute counts too (compiling, empty server) | warm up, then measure for some minutes
{warm} Averages | p50, p95 and p99
{tcp} The test program is too slow itself | check it alone, use several processes
{tcp} Different output lengths in A and B | fix the number of output tokens for speed tests
{app} Only speed, not quality | run a [quality test](evaluation.html) too: 4 bits is fast, but is it still right?
::

## Tools
::note One test with the tool of vLLM
vllm bench serve --model Qwen/Qwen3-8B || the client. The server is already running
--dataset-name random --random-input-len 2000 --random-output-len 300 || made-up texts with these lengths
--request-rate 7 --num-prompts 2000 || open test: 7 per second at random moments
--goodput ttft:500 tpot:30 || count only the answers within these limits (milliseconds)
--seed 5 || other texts than last time, so the cache does not help
::

For real services the makers of vLLM recommend **GuideLLM**. NVIDIA has its own tool, AIPerf. **MLPerf** is the official competition: fixed models, fixed limits, checked by others. For Llama 3.1 8B its interactive class asks for a first token within 0.5 seconds and 30 ms per token in the p99.

## Compare two settings like this
::steps A fair comparison
Change one thing | Only the engine, or only the number of bits.
Same texts, same moments | Save the requests of one real hour and play them again.
Whole curve for both | From nearly empty to broken.
Compare at your limit | "Requests per second within the limits", and dollars for them.
Do it twice | If the two runs differ by 5%, a win of 3% is noise.
::

::bars Requests per second within the limits (simulated)
Budget 2,048 tokens per step | 7 | 7 | good
Budget 512 tokens per step | 6 | 6 | warm
::

A small budget was meant to help. Here it makes things worse, because prompts are long and wait for their many small [pieces](chunked-prefill.html). You find such things only by measuring.

> tip: Say it like this in an interview|"I replay production-like traffic open loop with realistic length distributions, sweep the request rate, and plot p95 TTFT and TPOT against throughput. The capacity is the highest rate at which the SLOs still hold, so goodput, not peak tokens per second. I control for prefix cache hits, warm-up and output length, and I check quality separately."

## The official words
| They say | It means |
| **Concurrency** | How many requests are inside at the same time |
| **Load generator** | The program that sends the test requests |
| **Coordinated omission** | The tool waits together with the server, so the worst waits are never counted |
| **Saturation point** | From here on more requests bring no more answers per second |

!! One number is not a benchmark. Draw the curve from low to high load.
!! Capacity is the highest load at which your time limits still hold (goodput).
!! Test open: real people do not wait politely until the server is free.

?? A table shows "10,000 tokens per second". What do you ask?
With how many users, which lengths of text, and what were TTFT and TPOT?
?? Why does a closed test hide a problem?
Its clients stop asking while the server hangs, so few bad values are counted.
?? You run the same test twice and the second run is twice as fast. Why?
The prompts of the first run are still in the prefix cache.
?? What is goodput?
Requests per second that were answered within all promised limits.
?? Why fix the number of output tokens in a speed test?
Otherwise one system may look faster only because it wrote shorter answers.
