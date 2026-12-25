title: Monitoring: is it quick, is it good, what does it cost?
sum: A model server can be up and still be too slow, too expensive or simply wrong. Which numbers to watch, how to read them together, how to find the slow part of one request, and how to notice falling quality.
words: observability metrics logs traces tracing span dashboard prometheus grafana opentelemetry alerting slo percentile histogram p95 p99 vllm metrics kv cache usage queue drift quality monitoring canary feedback cost tracking gpu utilization
---
A normal program is either running or broken. A service with a language model has a third state: it runs, it is quick, all lights are green, and the answers are wrong. So you watch **three** things: speed, quality and cost.

> ex: Driving at night|The dashboard shows speed, fuel and temperature. All fine. But only the passenger with the map notices that you are driving to the wrong city. You need both, the dashboard and the passenger.

::stack Three kinds of notes that a system writes
cols: Kind | Example | Answers
{tcp} **Metric**: a number over time | 26 requests are waiting | Is something wrong right now?
{app} **Trace**: the way of one request | gateway 5 ms, search 60 ms, model 3 s | Where did the time go?
{plain} **Log**: a line about one event | 14:02:11 model answered 503 | What exactly happened?
::

## One slow request: read the trace
Anna complains that an answer took five seconds. Each part of the system wrote down when it began and ended, with the same number for this request. Put together, it looks like this:

::lanes A trace: where were the 5 seconds?
x: 0, 1 s, 2 s, 3 s, 4 s, 5 s
lane Search :: 0-0.5 0.5 s:cool
lane Waiting line :: 0.5-2.5 2 s waits:hot
lane Prefill :: 2.5-3 0.5 s:cool
lane Decode :: 3-5 2 s writes:ok
::

The model was not slow. The request stood in the queue for two seconds. More tuning of the model would change nothing here, one more card would.

## The whole server: six numbers
A server like [vLLM](serving-engines.html) offers dozens of numbers at the address `/metrics`. Start with these:

::stack The first dashboard
cols: Name in vLLM | What it tells you
{hot} `num_requests_waiting` | the queue. Should be near 0
{hot} `kv_cache_usage_perc` | how full the [pool of the KV cache](gpu-memory.html) is. At the top, new requests must wait
{warm} `time_to_first_token_seconds` | how long users wait for the first word
{warm} `inter_token_latency_seconds` | the pause between two tokens
{good} `prefix_cache_hits`, `prefix_cache_queries` | how much of the reading is saved
{plain} `num_preemptions` | users who were thrown out because of missing memory. Should be 0
::

Now look at the same numbers during a small accident. For two minutes the traffic doubles:

::matrix An overload, minute by minute (simulated: Llama 3.1 8B on one H100)
[ ]
cols: 1:40, 2:00, 2:20, 3:00, 3:40, 4:40, 5:00
rows: requests per second, GPU utilisation, KV cache full, waiting requests, first token (p95)
6, 12:warm, 12:warm, 12:warm, 12:warm, 4, 4
100%, 100%, 100%, 100%, 100%, 100%, 100%
16%:ok, 53%:warm, 89%:hot, 89%:hot, 89%:hot, 77%:warm, 13%:ok
0:ok, 4:warm, 26:hot, 114:hot, 241:hot, 10:warm, 0:ok
0.3 s:ok, 1.0 s:warm, 4.3 s:hot, 18 s:hot, 29 s:hot, 4.5 s:hot, 0.3 s:ok
::

Read it slowly, it teaches three things. The KV cache fills up **first**, before users suffer. The queue then grows without end, because more arrives than leaves. And the second row is useless.

### Why is "GPU utilisation" useless?
The famous number from `nvidia-smi` only says for how much of the time **some** program was running on the card. One single user is enough for 100%:

::bars Both times the tool shows 100% (Llama 3.1 8B, H100, calculated)
1 user | 205 tokens/s | 205 | hot
64 users | 6,531 tokens/s | 6531 | good
::

## Read numbers together
One number alone rarely tells the cause. Two together often do:

::stack From the sign to the cause
cols: First token | Pause between tokens | Usual cause
{hot} slow | normal | queue, or much longer prompts
{hot} normal | slow | very many users at once, or long contexts
{hot} jumps | jumps at the same moments | long prompts block the others: [cut them into portions](chunked-prefill.html)
{warm} slow since Tuesday | normal | cache hits fell: did somebody change the **beginning** of the prompt?
::

And count tokens, not only requests. If requests stay the same but tokens per request double, somebody changed a prompt or switched on [thinking](reasoning-models.html).

## Percentiles, not averages
The average hides the unlucky ones. So you look at the 95th [percentile](latency-measures.html): 95 of 100 requests are quicker than this. A server does not store every single time. It only counts how many were below certain steps:

::bars 2,000 requests, sorted by the time until the first token
up to 0.1 s | 420 | 420 | good
0.1 to 0.25 s | 890 | 890 | good
0.25 to 0.5 s | 540 | 540 | good
0.5 to 1 s | 80 | 80 | warm
1 to 2.5 s | 50 | 50 | hot
2.5 to 5 s | 20 | 20 | hot
::

```python
# seconds until the first token: (up to, requests so far), as a server reports it
steps = [(0.1, 420), (0.25, 1310), (0.5, 1850), (1.0, 1930), (2.5, 1980), (5.0, 2000)]

def percentile(share):
    want = share * steps[-1][1]
    low, before = 0.0, 0
    for high, count in steps:
        if count >= want:                              # it lies inside this step
            return low + (high - low) * (want - before) / (count - before)
        low, before = high, count

print([round(percentile(p), 2) for p in (0.5, 0.95, 0.99)])      # [0.2, 0.81, 2.5]
```

Half of the users wait 0.2 seconds. One of a hundred waits 2.5 seconds or longer.

> warn: Never average percentiles|Server A has a p95 of 0.2 s, server B of 2 s. The p95 of both together is **not** 1.1 s. Add up the counters of the steps first, then calculate.

## Is it still good?
No machine number shows a wrong answer. You need other signals:

::stack Four ways to notice bad answers
cols: Signal | How | Weak point
{tcp} People say it | thumbs up and down | only a few click
{tcp} People show it | ask the same again, leave, or copy the text | must be interpreted
{app} A judge looks | [another model](evaluation.html) checks 1 of 100 answers | the judge makes mistakes too
{good} Fixed exam | the same 200 questions every night | knows only old questions
::

The fixed exam is the best alarm after a change. A new model version, a "small" edit in the prompt, a new [quantized](quantization.html) file: each of them can break something that nobody was looking at.

::curve The nightly exam (example)
x: day
y: right answers, in %
xr: 0, 14
yr: 70, 98
xt: 0=0, 7=7, 14=14
yt: 70=70, 80=80, 90=90
line exam [good]: 0 91, 1 90, 2 92, 3 91, 4 91, 5 90, 6 91, 7 92, 8 81, 9 80, 10 81, 11 91, 12 90, 13 91, 14 91
mark 8 81 bl: new prompt
mark 11 91 a: old prompt again
::

## When should the phone ring?
At night, wake people only for what **users feel**, not for every strange number.

::stack Good alarms
cols: Alarm | Example
{hot} Now | 5% of the requests failed in the last 5 minutes
{hot} Now | p95 of the first token is over 1 second for 10 minutes
{warm} In the morning | the exam fell by more than 3 points
{warm} In the morning | the cost per question is twice as high as last week
{plain} Only on the screen | KV cache at 80%, one card is hot
::

> note: What may you store?|Questions contain names, illnesses and secrets. Store numbers always, texts only if it is allowed, shortened, and only for some weeks.

> tip: Say it like this in an interview|"I watch three groups. Speed: TTFT and inter-token latency as percentiles, queue length and KV cache usage, because they rise before users suffer. GPU utilisation I ignore, it is 100% with one user. Quality: a fixed evaluation set after each change, a sampled LLM judge and user feedback. Cost: tokens in, cached and out per team. Traces show where a slow request lost its time, and alerts fire on what users feel."

## The official words
| They say | It means |
| **Observability** | You can see from outside what happens inside |
| **Span** | One bar of a trace, for example the search |
| **Histogram** | It counts how many values lie in each step |
| **Prometheus, Grafana** | One collects the numbers, the other one draws them |
| **OpenTelemetry** | An open standard for traces, metrics and logs |
| **Drift** | The questions or the answers change slowly over the months |
| **Service level objective (SLO)** | The goal, for example 95% of the first words within one second |

!! A model service can be quick and wrong. Watch speed, quality and cost.
!! The queue and the KV cache warn you before the users do. GPU utilisation tells nothing.
!! Look at percentiles, and never average them.

?? What is a trace?
The way of one single request through all parts of the system, with the time each part took.
?? The first token is slow, the pause between tokens is normal. What do you suspect?
The request waited in the queue, or the prompts became longer.
?? Why does the KV cache tell you earlier than the latency that trouble comes?
As long as there is room, new users are taken in at once. Only when it is full do they start to wait.
?? Why can a GPU show 100% although it is almost idle?
The number only says that some program was running. Even a single user keeps it running, with a small part of its calculating power.
?? How do you notice that a new prompt made the answers worse?
Run the same fixed set of questions before and after the change and compare the results.
