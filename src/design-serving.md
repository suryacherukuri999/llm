title: Design an LLM platform: one address for all customers
sum: One address, many models, thousands of cards, paid by the token. A complete interview design: questions, estimate, drawing, token limits, fair queues, batch work at night, exact bills, and what happens when something breaks.
words: design llm inference api platform openai api bedrock system design interview serving platform multi tenant rate limit tokens per minute token bucket priority tier batch api metering billing usage events exactly once scheduler admission control 429 503 gpu pool canary rollout
---
This is **the** design question for inference jobs. Build what the big providers sell: programmers send a text to one address, get text back, and pay for the tokens. The engine inside one machine exists already ([vLLM, SGLang and others](serving-engines.html)). You design everything around it.

> ex: The power company|Everybody gets power from the same socket. The power stations are very expensive, so they should run evenly, day and night. A hospital pays more and is never cut off. Others heat their water at night, because it is cheaper then. And every kilowatt hour stands on the bill exactly once.

## 1. What should it do?
::stack Agree on this first
cols: What | How well
{plain} One API for many models, streaming | first word: 95% within 1 second (prompts up to 8,000 tokens)
{plain} Three services: fast, normal, batch | batch: within 24 hours, for half of the price
{plain} Limits for each customer | nobody can take the place of the others
{plain} Exact usage and bill | each token counted once, not zero times and not twice
{plain} It keeps running | 99.9%, also when a machine or a region fails
::

Say what you leave out: training, the inside of the engine, and the chat app that people see. The app is [the next design](design-chatgpt.html).

## 2. How big is it?
::note An estimate with our own assumptions
600 million requests a day || about 7,000 per second, in the busy hours twice as many: 14,000
× 1,500 tokens in, half of them stored || 21 million tokens per second arrive
× 250 tokens out || 3.5 million tokens per second go out
14,000 × 6.8 seconds per answer || about 95,000 open connections at the same time
600 million × 300 bytes || 180 GB of usage records per day: easy
::

For the cards we use the machine time per request from [the big estimate](estimate-70b.html). 70% of the requests go to an 8B model, 30% to a 70B model:

::bars Who needs the cards? (H100, planned with 70% load)
8B: 70% of the requests | 740 cards | 740 | good
70B: 30% of the requests | 2,240 cards | 2240 | hot
::

So a request is not a unit. One can cost a hundred times as much as another. That is why everything on this page counts **tokens**.

## 3. The interface
::note One request and its answer
POST /v1/chat/completions || the form that most tools know
"model": "medium-70b" || which model
"messages": [...] || the whole chat, the [server remembers nothing](press-enter.html)
"max_tokens": 500, "stream": true || the upper limit, needed for planning
"service": "fast" || or "normal". Batch has its own address for files
data: {"text": "The"} || [streaming](streaming.html), one event per piece
data: {"read": 1500, "stored": 750, "written": 212} || the last event tells what is on the bill
::

## 4. The drawing
::flow Follow the middle column from top to bottom
Programmer:c@0,0 | API layer:lb@1,0 | Limits:cache@2,0
Batch jobs:st@0,1 | Queues, one per model:q@1,1 | Billing:db@2,1
Autoscaler:x@0,2 | Scheduler:hl@1,2 | Event log:q@2,2
Model store:st@0,3 | Copies of the models:s@1,3
Programmer > API layer
API layer <> Limits
API layer > Queues, one per model
Batch jobs ~> Queues, one per model
Queues, one per model > Scheduler
Scheduler > Copies of the models
Autoscaler > Copies of the models
Model store > Copies of the models
Copies of the models > Event log: tokens used
Event log > Billing
Billing > Limits: money left
::

::steps The way of one request
API layer | who are you, is the form right, count the tokens of the prompt | a few ms
Limits | enough tokens left? Reserve them, else stop here with a 429 | 1 ms
Queue | wait for a place, sorted by service and by customer | 0 ms to 1 s
Scheduler | choose the copy that [knows the beginning](autoscaling-routing.html) and is not too full | 1 ms
Copy | [continuous batching](batching.html), stream the tokens back | seconds
Event log | write down what was really used | later, nobody waits
::

The scheduler gives work only to a copy that has room. The rest waits in the queue in front, not inside the machines. So the order can still be changed, and nothing is lost when a copy dies.

## 5. Four hard parts
### Limits in tokens
A customer may use, for example, 60,000 tokens per minute. A **token bucket** does this: a bucket fills slowly, and each request takes something out. The length of the answer is not known yet, so we [reserve and give back](gateway.html):

```python
class TokenBucket:
    """Fills with `rate` tokens per second and holds at most `size`."""
    def __init__(self, rate, size):
        self.rate, self.size, self.level, self.last = rate, size, size, 0.0

    def take(self, tokens, now):
        self.level = min(self.size, self.level + (now - self.last) * self.rate)
        self.last = now
        if tokens > self.level:
            return round((tokens - self.level) / self.rate, 1)     # seconds to wait
        self.level -= tokens
        return 0                                                   # come in

    def give_back(self, tokens):
        self.level = min(self.size, self.level + tokens)

ben = TokenBucket(rate=1000, size=60_000)            # 60,000 tokens per minute
print(ben.take(40_000 + 2_000, now=0))               # 0      reads 40,000, writes up to 2,000
ben.give_back(2_000 - 150)                           # the answer had only 150 tokens
print(ben.take(25_000, now=1))                       # 4.2    error 429, "come back in 5 seconds"
print(ben.take(25_000, now=6))                       # 0      now there is enough
```

### One customer must not block the others
::lanes Anna sends four long jobs at once, then Ben and Cara ask something short
x: 0, 2 s, 4 s, 6 s, 8 s, 10 s
lane One line for all :: 0-1 Anna:warm; 1-2 Anna:warm; 2-3 Anna:warm; 3-4 Anna:warm; 4-4.4 Ben:ok; 4.4-4.8 Cara:cool
lane A line for each :: 0-1 Anna:warm; 1-1.4 Ben:ok; 1.4-1.8 Cara:cool; 1.8-2.8 Anna:warm; 2.8-3.8 Anna:warm; 3.8-4.8 Anna:warm
::

Inside each service every customer has a separate line. The next one is the customer who got the [fewest tokens](scheduling.html) so far. Very long prompts get their own copies, so that they do not slow down the short ones.

### Batch fills the valleys
The cards are bought for the busy hours. At night most of them would sleep. Batch jobs take exactly these hours. That is why they can be sold for half of the price.

::curve One day: people first, batch fills the rest (example)
x: hour of the day
y: % of the cards in use
xr: 0, 24
yr: 0, 100
xt: 0=0, 6=6, 12=12, 18=18, 24=24
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line people [hot]: 0 35, 2 24, 4 20, 6 24, 8 35, 10 50, 12 65, 14 76, 16 80, 18 76, 20 65, 22 50, 24 35
line with batch [good]: 0 88, 14 88, 16 90, 18 88, 24 88
mark 4 20 b: 20% at 4 o'clock
::

If the 24 hours are nearly over, a batch job climbs in the queue and may use normal places.

### Count each token exactly once
The engine knows best how many tokens it read and wrote. It sends one event per request into a log. Networks lose messages, so it sends again until it gets an "OK". Then the same event can arrive twice. The number of the request saves us:

::seq Sent twice, counted once
Engine | Event log | Billing
0>1: r-81: 1,500 read, 212 written
1x>0: "OK" is lost
0>1: r-81: 1,500 read, 212 written
1>2: r-81
2: writes 212 tokens for r-81
1>2: r-81
2: knows r-81 already, does nothing
::

The limits use a quick, rough sum. The bill uses the exact table.

## 6. When something breaks
::stack Expect these questions
cols: What happens | What we do
{plain} A machine dies | before the first word: repeat on another copy, nobody sees it. In the middle: tell the user honestly
{plain} Too many requests for one model | stop batch, then refuse "normal" with a 503, keep "fast" alive
{plain} One customer is over the limit | 429 with the waiting time. This is the customer's limit, a 503 is our fault
{plain} A whole region is gone | send people to the next one, only to countries that are allowed. Expect more reading: its prefix caches are empty
{plain} The store of the limits is down | let requests in for some minutes with a rough local limit, and count later
{plain} A new version is bad | 1% of the traffic first, then 10%, then all. The old copies stay warm
::

> tip: Say it like this in an interview|"I separate four things: a stateless API layer, admission control in tokens, a scheduler with one queue per model, and pools of replicas. Requests wait in front of the engine, not inside, so I can apply priority and per-tenant fairness and route by prefix cache and free KV memory. Batch traffic fills the valleys. Metering is an at-least-once event stream, made exactly-once by an idempotent write on the request id. Under overload I shed batch first and reject early."

## The official words
| They say | It means |
| **Multi-tenancy** | Many customers share the same machines |
| **TPM, RPM** | Tokens per minute and requests per minute, the usual limits |
| **Load shedding** | Refusing some work early, so that the rest stays quick |
| **Canary rollout** | A new version first gets 1% of the traffic |
| **Idempotency** | Doing it twice has the same effect as once |

!! Requests differ a hundred times in size, so limits, queues, routing and bills count tokens.
!! Let work wait in front of the machines. There you can still sort, share fairly and refuse.
!! Send usage events again until they arrive, and use the request number to count them once.

?? What is the difference between 429 and 503?
429: this customer has used up their limit. 503: the platform itself is full or broken.
?? Why are batch jobs cheaper?
They use hours in which the cards would stand still, and nobody waits for them.
?? Why does the scheduler not send everything to the machines at once?
What waits inside a machine cannot be sorted any more and is lost if it dies.
?? How do you avoid charging a request twice?
Each event carries the number of the request. The billing table accepts each number only once.
?? Why should a new customer in another region expect slower first words after a failure?
The prefix caches there do not know these texts, so everything must be read again.
