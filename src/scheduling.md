title: Scheduler: who comes next?
sum: Before every step a small program decides who may enter, who waits and who must leave. First come first served, short jobs first, priorities, fairness, and what to do when the memory or the time runs out.
words: scheduler scheduling fcfs priority shortest job first preemption recompute swap fairness vtc virtual token counter admission control queue overload head of line blocking max_num_seqs waiting running
---
A serving engine makes 50 to 200 steps per second. Before each one a small program on the normal processor decides what goes in: the **scheduler**. The model does the hard work, but the scheduler decides if the users are happy.

> ex: Emergency room|The nurse at the entrance does not simply take people in the order of the door. A heart attack goes first. Someone with a cut finger waits, but not forever. And when all beds are full, somebody who is better moves to a chair. Three decisions: who comes in, in which order, and what to do when it is full.

## Two lines and one loop
::flow What happens before every step
New request:c@0,0 | Waiting:q@1,0 | Running:hl@2,0
Finished:ok@2,1 | Thrown out:bad@1,1
New request > Waiting
Waiting > Running: room for tokens and blocks?
Running > Finished: last token
Running > Thrown out: memory full
Thrown out > Waiting: back to the front
::

The loop asks four questions, in this order:

::steps One round of the scheduler
Who is finished? | Give the answer back, free the [blocks](paged-attention.html).
Do all writers have a block for the next token? | If not, somebody must leave.
How much of the token budget is left? | [Writers first](chunked-prefill.html), then pieces of prompts.
Who from the waiting line may come in? | Only if places, tokens and blocks are enough.
::

## In which order?
The normal rule is **first come, first served** (FCFS). It is simple and fair, but one long job can block many short ones:

::lanes One free place, three people. Dev came first
x: 0, 2 s, 4 s, 6 s, 8 s, 10 s, 12 s, 14 s
lane First come :: 0-5 Dev, 10 s:hot; 5-5.5 A:ok; 5.5-6.5 Ben:cool
lane Short first :: 0-0.5 A:ok; 0.5-1.5 Ben:cool; 1.5-6.5 Dev, 10 s:hot
::

::bars Average waiting time
First come, first served | 7 s | 7 | hot
Shortest first | 1.3 s | 1.33 | good
::

Shortest first is better on average. But nobody knows the length of an answer before it is written. Some systems let a small model guess which answers will be short. And there must be a rule that Dev does not wait for ever: the longer somebody waits, the higher they climb.

::stack Rules for the order
cols: Rule | Good | Bad
{plain} First come, first served | simple, nobody is forgotten | long jobs block short ones
{good} Shortest first | small average waiting time | needs a guess, long jobs can starve
{tcp} Priority | people before nightly jobs | someone must give the priorities
{warm} Fair share | one busy customer cannot take everything | needs counting
::

In vLLM you choose between `fcfs` and `priority`.

## Fair for all customers
Anna's script sends 1,000 requests at once. Ben sends one. With "first come, first served" Ben waits behind all of Anna's. A fair scheduler counts how many tokens each customer has already got, and takes the one with the **smallest** number:

```python
served = {"Anna": 0, "Ben": 0}
waiting = {"Anna": [(500, 200)] * 1000, "Ben": [(300, 100)] * 2}      # tokens in, out

order = []
for _ in range(6):
    who = min((w for w in waiting if waiting[w]), key=lambda w: served[w])
    tokens_in, tokens_out = waiting[who].pop(0)
    served[who] += tokens_in + 2 * tokens_out           # writing costs more than reading
    order.append(who)
print(order)     # ['Anna', 'Ben', 'Ben', 'Anna', 'Anna', 'Anna']
```

Ben's two requests come at once, and then Anna gets all the rest. Nothing stays idle. This idea is called the **virtual token counter**.

## When the memory is full
Nothing is reserved, so all writers can grow at the same time until no block is left. Then the scheduler must throw somebody out, usually the one who came last. This is **preemption**. Nothing is lost for the user, but the text pauses. There are two ways to continue later:

::cells Cara has 3,000 tokens in the cache and must leave
row Calculate again: throw away the cache:hot, wait, read everything again (0.1 s of the card):warm, go on:ok
row Move out: copy 0.4 GB to normal memory:cool, wait, copy it back (0.01 s):cool, go on:ok
::

vLLM throws away and calculates again, because it is simple and often a part is still found by [prefix caching](prefix-caching.html). Moving out is quicker for long texts ([offloading](kv-offloading.html)).

> warn: A warning in the log|If you see many preemptions, the card works twice for the same text. Allow fewer users at the same time, give more memory to the cache, or add a card.

## When too many people come
The waiting time does not grow evenly. It stays near zero for long, and then it explodes:

::curve A server with 100 places, each needed for 10 seconds (calculated)
x: load in % of what the server can do
y: waiting time of the slowest 5%, in s
xr: 50, 100
yr: 0, 30
xt: 50=50, 60=60, 70=70, 80=80, 90=90, 100=100
yt: 0=0, 10=10, 20=20, 30=30
line waiting time [hot]: 50 0, 70 0, 80 0, 90 1.5, 92 2.3, 95 4.6, 97 8.7, 98 13.7, 99 28.7
band 50 88 [good]: almost nobody waits
::

So do not run a service with people at 98%. And if the load is above 100%, the line grows without end, and **everybody** gets a bad answer. Then it is better to say "no" to some, early and quickly:

- Limit the length of the line. The next request gets an error at once (HTTP 429 or 503) and can try another server.
- Refuse before reading. If the answer will be too late anyway, the reading would be wasted work.
- Let jobs without a hurry (nightly summaries) use the empty places, and push them out first.

::cells Two kinds of work share one card
row Day: person:ok, person:ok, person:ok, person:ok, person:ok, person:ok, job:cool
row Night: person:ok, job:cool, job:cool, job:cool, job:cool, job:cool, job:cool
note: People first. The jobs fill what is empty, so the card is always busy.
::

> tip: Say it like this in an interview|"Per iteration the scheduler runs decodes first, then prefill chunks within the token budget, and admits new requests only if KV blocks are free. FCFS is the default; priorities or a fair-share counter handle several tenants. When blocks run out it preempts the newest request and recomputes it later. Under overload I use admission control: a bounded queue and early rejection, because a request that misses its deadline is wasted work."

## The official words
| They say | It means |
| **Virtual token counter (VTC)** | It counts the tokens of each customer. The one with the fewest comes next |
| **Head-of-line blocking** | One large request in front stops everybody behind it |
| **Swapping** | The cache of a stopped user moves to the normal memory |
| **Load shedding** | Refuse some requests early, so that the others stay quick |
| **max_num_seqs** | vLLM's setting: the most requests in one step |

!! Before each step the scheduler decides who writes, who reads and who may come in.
!! "First come, first served" is simple. Short first, priorities and fair shares solve special problems.
!! Waiting times explode above about 95% load. Refuse early instead of answering everybody too late.

?? What is preemption?
A running request loses its place because the memory is full, and continues later.
?? Why can the scheduler not simply take the shortest answer first?
The length of an answer is not known before it is written. It can only be guessed.
?? Dev waits 4 s, Anna 0 s, Ben 5 s. What is the average waiting time?
3 seconds.
?? One customer sends 10,000 requests at once. What protects the others?
A fair-share counter per customer, or a limit on requests.
?? Why is a quick "no" better than a slow answer when the server is overloaded?
The request can go elsewhere, and the server does not waste work on answers that come too late.
