title: Routing and autoscaling: many servers behind one address
sum: Ten copies of the model stand behind one address. Which one gets the next request? When do you start an eleventh, why does that take minutes, and how do you stop one without cutting off anybody?
words: routing load balancing cache-aware routing prefix affinity autoscaling cold start warm pool queue depth kv cache usage scale to zero draining sleep mode keda replicas least loaded round robin
---
One card serves perhaps a hundred people. For more you start **copies** of the server, and something in front must send each request to one of them: a **router**. Something else must decide how many copies run: the **autoscaler**. Both exist for normal websites, too. But with LLMs the usual rules fail.

> ex: The tills in a supermarket|A good manager sends you to the shortest line. But if the cashier at till 3 already has half of your things on the belt, till 3 is better. And opening a new till takes five minutes: the cashier must come, count the money, start the computer. If you call when the lines are long, it is too late.

::flow The parts
Users:c@0,1 | Router:lb@1,1 | Server 1:s@2,0
Server 2:s@2,1
Server 3, starting:x@2,2 | Autoscaler:hl@1,2
Users > Router
Router > Server 1
Router > Server 2
Autoscaler > Server 3, starting: one more
Router ~> Autoscaler: length of the line
::

## Routing: why "the emptiest server" is not enough
Normal websites send each request to the server with the least work. For chats this destroys the [prefix cache](prefix-caching.html): message 2 lands on a server that has never seen message 1. Let us simulate 300 chats with 6 messages on 4 servers:

```python
import random

def simulate(choose, servers=4, chats=300, turns=6):
    random.seed(1)
    seen = [{} for _ in range(servers)]            # server -> chat -> tokens in its cache
    load = [0] * servers                           # tokens each server had to read
    for turn in range(turns):
        for chat in random.sample(range(chats), chats):         # in any order
            text = 1500 + 400 * turn + random.randint(50, 150)  # rules + chat + question
            new = [text - max(seen[s].get(chat, 0), 1500 if seen[s] else 0)
                   for s in range(servers)]
            s = choose(new, load)
            load[s] += new[s]
            seen[s][chat] = text + 300             # the answer is in the cache, too
    return sum(load) // 1000, [n // 1000 for n in load]

emptiest = lambda new, load: load.index(min(load))
known    = lambda new, load: new.index(min(new))
both     = lambda new, load: min(range(4), key=lambda s: new[s] + load[s] - min(load))
for rule in (emptiest, known, both):
    print(simulate(rule))
# (1183, [296, 296, 295, 295])     thousand tokens to read, and per server
# (181, [181, 0, 0, 0])
# (200, [49, 50, 49, 50])
```

::bars Tokens to read for the same 1,800 messages
Always the emptiest server | 1,183,000 | 1183 | hot
Always the server that knows most | 181,000 | 181 | warm
Both together | 200,000 | 200 | good
::

::cells What each server had to do (thousand tokens)
row Emptiest: 296:hot, 296:hot, 295:hot, 295:hot
row Knows most: 181:hot, 0, 0, 0
row Both: 49:ok, 50:ok, 49:ok, 50:ok
::

The second rule saves work, but everybody stands in one line. The third one adds up: "how much must I read here" plus "how long is the line here".

This is called **cache-aware routing**. The router keeps a list of which blocks lie on which server. Ready programs: the router of SGLang, NVIDIA Dynamo, llm-d for Kubernetes. A simple version without a list: always send the same chat to the same server, unless it is too full.

## When do you need one more copy?
::stack Good and bad signs
cols: Sign | Says what?
{good} Length of the waiting line | the best sign: people wait right now
{good} KV cache used in % | above about 90% new people cannot come in
{good} p95 of the [TTFT](latency-measures.html) | the users already feel it
{hot} "GPU utilisation" | useless: it shows 100% even with one single user
{hot} Requests per second | one request can be a word or a book
::

Why is the utilisation useless? It only says that **some** program was running on the card. A single user keeps it running all the time, although [99% of the calculating power is idle](memory-bound.html). In vLLM the good numbers are called `num_requests_waiting` and `kv_cache_usage_perc`.

## The cold start
A new copy of a normal web program is ready in seconds. Here it takes minutes:

::lanes Starting a server for a 70B model (an example)
x: 0, 1 min, 2 min, 3 min, 4 min, 5 min, 6 min
lane Find a free machine :: 0-2 :hot
lane Load the program, 10 GB :: 2-2.4 :warm
lane Load 141 GB of weights :: 2.4-4.4 :hot
lane Compile and warm up :: 4.4-5 :warm
lane First answers :: 5-6 :ok
::

In these five minutes the old servers get everything alone. So the number of cards always runs behind the number of people:

::curve Morning: people come faster than machines
x: time
y: requests per second
xr: 0, 60
yr: 0, 100
xt: 0=8:00, 15=8:15, 30=8:30, 45=8:45, 60=9:00
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line people [hot]: 0 15, 10 20, 15 35, 20 60, 25 75, 30 80, 45 82, 60 82
line servers can do [good]: 0 25, 18 25, 18.1 45, 24 45, 24.1 65, 30 65, 30.1 90, 60 90
mark 21 45 br: people above the green line must wait
::

::stack How to be faster
cols: Trick | What it saves
{good} Keep some reserve: scale at 70%, not at 95% | gives you the minutes that you need
{good} Look at the clock: every day at 8 the load rises | start the copies before
{tcp} Weights on a disk in the machine, not far away | minutes for a large model
{tcp} Copy the [compiled programs](compilers.html) along | a part of the warm up
{warm} Sleeping copies: weights in the normal memory | wakes up in seconds
{plain} Overflow to a bought API | no waiting at all, but other costs
::

## Stopping without cutting anybody off
An answer can run for a minute. If you simply switch a server off, 100 people lose their text. So you **drain** it:

::steps One copy too many
The router sends no new requests | The server is still running.
Running answers are finished | This can take a minute or two. Set a limit, for example 5 minutes.
The caches move out, if there is a [shared store](kv-offloading.html) | Otherwise the chats are read again elsewhere.
Now the machine is switched off | Wait a while before you do this, otherwise you start and stop all day.
::

## Many models, few cards
Often a company has 20 models, and most are used twice a day. **Scale to zero** means: no copy runs until somebody asks. That saves money, but the first person waits for the cold start. In between lies **sleeping**: the weights wait in the normal memory and the card works for another model. vLLM calls this sleep mode.

> tip: Say it like this in an interview|"I route by a score: tokens that still must be prefilled on that replica plus its queue, so I get cache hits without hot spots. I scale on queue depth, KV cache usage and TTFT, not on GPU utilisation, which is meaningless for LLMs. Because a cold start takes minutes, I keep headroom, scale predictively, and keep weights and compile caches local. On scale-in I drain, because requests are long-lived."

## The official words
| They say | It means |
| **Load balancing** | Sharing the requests among the copies |
| **Round robin** | Each copy in turn |
| **Session affinity** | The same chat always goes to the same copy |
| **KEDA** | A tool that adds copies in Kubernetes when a number grows, for example the queue |
| **Warm pool** | Machines that are ready and only wait for work |

!! Good routing looks at two things: where is the text already known, and how long is the line there.
!! Scale by the waiting line, the KV cache and TTFT. "GPU utilisation" is always near 100% and says nothing.
!! A new copy needs minutes. Keep a reserve and start early.

?? Why does "always the emptiest server" cost six times as much reading in our simulation?
Each message lands on another server, and there the whole chat must be read again.
?? And why not always the server that knows the text best?
Everybody would go to the same server, because all share the same rules.
?? What takes the longest in a cold start?
Finding a free machine and loading the weights.
?? The GPU utilisation is 100%. Do you need another card?
You do not know. Look at the waiting line and the KV cache.
?? What does "drain a server" mean?
It gets no new requests, finishes the running ones, and only then it is stopped.
