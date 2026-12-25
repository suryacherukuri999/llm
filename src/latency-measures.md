title: TTFT, TPOT and the other numbers of speed
sum: "How fast is your model?" has no single answer. The five numbers that everybody uses, what they mean for the user, why averages lie, and good target values.
words: latency metrics ttft tpot itl inter-token latency end to end latency throughput tokens per second goodput slo sla percentile p50 p95 p99 tail latency queue time mlperf targets measure why is the first token slow first token latency
---
Anna says: "The new server is faster." Ben says: "No, it is slower." Both measured, and both are right. Anna looked at the first word, Ben at the end of the text. For an LLM you need at least three numbers, and you should know which one matters for your product.

> ex: An evening in a restaurant|How long until the first plate comes? How long between the plates? How long is the whole evening? And how many guests does the kitchen serve in one hour? Four questions, four different answers, and the owner and the guest care about different ones.

## The time line of one request
::lanes One request from the click to the last word
x: 0, 0.2 s, 0.4 s, 0.6 s, 0.8 s, 1 s
lane Server :: 0-0.7 queue:dim; 0.7-2 prefill:hot; 2-2.6 t2:ok; 2.6-3.2 t3:ok; 3.2-3.8 t4:ok; 3.8-4.4 t5:ok; 4.4-5 t6:ok
lane Measure :: 0-2 TTFT:warm; 2-2.6 gap:cool; 2.6-3.2 gap:cool; 3.2-5 ...:dim
lane Whole :: 0-5 end-to-end time
::

::stack The five numbers
cols: Name | Question | What decides it
{warm} **TTFT**, time to first token | When does something appear? | queue + [prefill](prefill-decode.html) + network
{good} **TPOT**, time per output token | How fast does the text flow? | one decode step
{plain} **End-to-end time** | When is it finished? | both, and the length of the answer
{tcp} **Throughput** | How much does the whole system produce? | tokens per second of all users together
{app} **Goodput** | How much of it was quick enough? | requests per second that keep all limits
::

::note The formula that connects them
end-to-end = TTFT + (tokens − 1) × TPOT || the first token is in TTFT already
= 0.4 s + 299 × 0.025 s || example: 300 tokens, 25 ms each
= 7.9 s || most of it is writing
1 / TPOT = 40 tokens per second || the speed that the user sees
::

**TPOT and ITL.** ITL (inter-token latency) is the gap between two tokens. TPOT is the average of all gaps of one answer. Many tools use both words for the same thing. The difference matters when the text jerks:

::lanes Two answers with the same average
x: 0, 0.1 s, 0.2 s, 0.3 s, 0.4 s, 0.5 s
lane Even :: 0-0.8 t:ok; 0.8-1.6 t:ok; 1.6-2.4 t:ok; 2.4-3.2 t:ok; 3.2-4 t:ok; 4-4.8 t:ok
lane Jerky :: 0-0.5 t:ok; 0.5-1 t:ok; 1-1.5 t:ok; 1.5-3.8 nothing comes:hot; 3.8-4.3 t:ok; 4.3-4.8 t:ok
::

Both have the same TPOT of 80 ms. But in the second one the user sees a hole. That happens when [a long prefill of another user](chunked-prefill.html) comes in between. So look at the **worst gaps**, not only at the average.

## Averages lie
100 people use your service. 90 wait 0.3 seconds, 6 wait 1 second, and 4 wait 8 seconds. The average is 0.65 seconds. That sounds fine, but **nobody** waited 0.65 seconds, and four people have gone away.

So we sort all values and look at positions. **p50** is the value in the middle: half are faster. **p95**: 95 of 100 are faster or equal. **p99**: the slowest 1 of 100.

::curve 100 waiting times, sorted from fast to slow
x: request number after sorting
y: seconds
xr: 0, 100
yr: 0, 9
xt: 0=0, 25=25, 50=50, 75=75, 100=100
yt: 0=0, 2=2, 4=4, 6=6, 8=8
line waiting time [hot]: 1 0.3, 90 0.3, 91 1, 96 1, 97 8, 100 8
mark 50 0.3 a: p50 = 0.3 s
mark 95 1 al: p95 = 1 s
mark 99 8 al: p99 = 8 s
::

A good promise is made with percentiles: "p95 of TTFT is under 1 second, p95 of TPOT is under 50 ms." Such a promise is called an **SLO** (service level objective).

> note: Why the slow ones matter|An agent makes 20 calls for one job. If 4 of 100 calls are slow, then 1 − 0.96²⁰ = 56% of all jobs contain at least one slow call. The rare case becomes the normal case.

## What is good enough?
::stack Typical targets
cols: Product | TTFT | TPOT | Why
{good} Chat | under 1 s | under 50 ms | 20 tokens per second are faster than you read
{hot} Code completion while typing | under 0.2 s | very short answers | the programmer types on
{hot} Voice | under 0.3 s | at least as fast as speech | silence feels broken
{warm} Agents | under 2 s | as small as possible | nobody reads, the next step waits
{plain} Night jobs | does not matter | does not matter | only throughput and price count
::

And what do experts demand? MLPerf is the best known speed contest for AI computers. Its rules say what counts as quick enough. 99 of 100 requests must keep the limit:

::stack Limits in the MLPerf rules (2026): TTFT / TPOT
cols: Model | Normal server | Interactive
{plain} Llama 3.1 8B | 2 s / 100 ms | 0.5 s / 30 ms
{plain} Llama 3.1 405B | 6 s / 175 ms | 4.5 s / 80 ms
{plain} DeepSeek-R1, thinks long | 2 s / 80 ms | 1.5 s / 15 ms
{plain} gpt-oss 120B | 3 s / 80 ms | 2 s / 20 ms
::

Thinking models have the hardest limits per token. They write thousands of tokens that nobody reads, and the user waits for the end.

## Goodput: only quick answers count
A server that answers everybody too late has a wonderful throughput and unhappy users. **Goodput** counts only the requests that kept all limits.

::bars Two servers, limit: TTFT under 1 s and TPOT under 50 ms
Server A, all requests | 100 per second | 100
Server A, in time (60%) | 60 per second | 60 | hot
Server B, all requests | 80 per second | 80
Server B, in time (95%) | 76 per second | 76 | good
::

A wins the advertisement, B wins the users.

## Measuring it yourself
You need only the times at which the tokens arrived:

```python
import numpy as np

def measure(sent, arrivals):
    gaps = np.diff(arrivals)
    return {"ttft": round(float(arrivals[0] - sent), 3),
            "tpot": round(float(gaps.mean()), 3),
            "worst gap": round(float(gaps.max()), 3),
            "end to end": round(float(arrivals[-1] - sent), 3)}

print(measure(0, [0.4, 0.45, 0.5, 0.55, 0.78, 0.83]))
# {'ttft': 0.4, 'tpot': 0.086, 'worst gap': 0.23, 'end to end': 0.83}

waits = [0.3] * 90 + [1.0] * 6 + [8.0] * 4
print(round(np.mean(waits), 2), np.percentile(waits, [50, 95, 99]))   # 0.65 [0.3 1.  8. ]
```

Measure **at the user**, not only in the server: the network and your own program add time too. And measure with realistic lengths: TTFT grows with the question, the end-to-end time with the answer. More about fair tests: [benchmarking](benchmarking.html).

> tip: Say it like this in an interview|"First I ask what the product is. For chat I promise p95 of TTFT under one second and p95 of TPOT under 50 milliseconds. TTFT is queue plus prefill, TPOT is the decode step. I report percentiles, not averages, and I compare servers by goodput, that is, requests per second within the limits."

## The official words
| They say | It means |
| **Tail latency** | The time of the slowest few requests, for example p99 |
| **Service level agreement (SLA)** | The promise to a customer, often with money back |
| **End-to-end latency** | From the question to the last word |
| **Metric** | A number that you watch over time |

!! TTFT is the wait for the first token (queue + prefill). TPOT is the time per following token (decode).
!! End-to-end time = TTFT + (tokens − 1) × TPOT.
!! Report p95 and p99, not the average, and count goodput: only requests within the limits.

?? TTFT 0.5 s, TPOT 20 ms, 201 tokens. When is the answer complete?
0.5 + 200 × 0.02 = 4.5 seconds.
?? What does p95 = 1 second mean?
95 of 100 requests took 1 second or less.
?? The average TPOT is fine, but users complain about pauses. What do you look at?
The single gaps (ITL), above all the largest ones.
?? Why is goodput better than throughput?
It counts only requests that were quick enough. Late answers are worth little.
?? Which number is unimportant for a job that runs at night?
TTFT and TPOT. Only the total throughput and the price count.
