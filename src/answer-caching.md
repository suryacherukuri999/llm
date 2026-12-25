title: Response caching: do not ask the same thing twice
sum: The cheapest answer is the one that no model has to write. Exact and semantic caches, what belongs into the key, when an answer is too old, and why similar questions are dangerous.
words: response cache exact cache semantic cache embedding cache redis ttl invalidation cache key gptcache vcache threshold false hit cache stampede single flight warming prompt caching vs response caching personalised answers cost saving
---
In a help chat hundreds of people ask every day when the shop is open. Each time a model reads 2,000 tokens and writes 50. A **cache** in front of the model keeps finished work: the second person gets the answer of the first one. It costs nearly nothing and is there in milliseconds.

> ex: The sign on the bakery door|"Open from 7 to 18." Nobody needs to ask the baker any more. But a sign has two dangers. Somebody forgets to change it when the hours change. And it must not hang on the wrong door.

These two dangers, **too old** and **wrong person or wrong question**, are what this lesson is about.

## Four places to save work
::flow The way of a question, and what can be reused
Question:c@0,0 | Answer cache:cache@1,0 | Finished answer:ok@2,0
Embedding cache:cache@0,1 | Search cache:cache@1,1 | Index:db@2,1
Answer:ok@0,2 | Model:hl@1,2 | Prefix cache:cache@2,2
Question > Answer cache
Answer cache +> Finished answer: known
Answer cache ~> Embedding cache: new
Embedding cache > Search cache: vector
Search cache ~> Index: new search
Search cache > Model: pieces
Model <> Prefix cache: beginning
Model > Answer
::

Three of them lie in your program, for example in a database in memory such as Redis. The last one, the [prefix cache](prefix-caching.html), lies in the server of the model and works in another way:

::stack Do not mix these two up in an interview
cols: | Answer cache | Prefix cache
{plain} Keeps | the finished text | K and V of the beginning
{plain} Hit when | the whole question is the same (or similar) | the first tokens are exactly the same
{plain} Saves | everything | only the reading of the old part
{plain} The model writes | nothing | a new answer
{plain} Can it be wrong? | **yes** | no, the result is the same as without
::

## Exact: the same question, letter by letter
The question becomes a **key**, a short fingerprint of the text. If the key is in the store, the answer goes back.

::seq Two people, one calculation
Anna | App | Cache | Model
0>1: When are you open?
1>2: key 4f2a?
2x>1: not here
1>3: ask the model
3>1: From 9 to 18.
1>2: keep it for 1 hour
1+>0: From 9 to 18.
--- Ben, two minutes later: "when are you open"
1>2: key 4f2a?
2+>1: From 9 to 18.
::

Small differences (big letters, spaces, the question mark) are taken away before. Everything else that changes the answer must go **into the key**. If you forget one of these, somebody gets a wrong answer:

::note What belongs into the key
the cleaned question || of course
model and its version || another model, another answer
version of your rules (system prompt) || you changed a rule yesterday
language, settings, tools || they change the text
customer or group || Ben must never see Anna's order
version of the data || new opening hours, new key
::

```python
import hashlib, json, time

store = {}

def key(question, facts):
    text = " ".join(question.lower().split()).rstrip("?!. ")        # small differences away
    return hashlib.sha256(json.dumps([text, facts], sort_keys=True).encode()).hexdigest()

def ask(question, model, facts, keep_seconds=3600):
    k = key(question, facts)
    if k in store and store[k][0] > time.time():
        return store[k][1], "from the cache"
    answer = model(question)                                        # slow and expensive
    store[k] = (time.time() + keep_seconds, answer)
    return answer, "from the model"

def model(question):                                                # stands for the real one
    return "From 9 to 18."

facts = {"model": "llama-3.1-8b", "rules": 7, "language": "en", "data": "1 December"}
print(ask("When are you open?", model, facts))         # ('From 9 to 18.', 'from the model')
print(ask("when are you  open", model, facts))         # ('From 9 to 18.', 'from the cache')
facts["data"] = "20 December"                          # new data: the old key is never used again
print(ask("When are you open?", model, facts))         # ('From 9 to 18.', 'from the model')
```

## Semantic: a similar question
People rarely write the same words. A **semantic cache** turns the question into a [vector](vector-search.html) and looks for an old question nearby. If one is near enough, its answer is used.

::map Is an old question near enough?
size: 100, 52
px: 560
circle 27 25 17 [ok] a: near enough
dot 27 28 b: "When are you open?"
dot 28 18 [hot] a: "Opening hours?"
dot 76 14 b: "Where is my parcel?"
dot 80 36 b: "Can I pay later?"
::

That sounds perfect and is dangerous. Embeddings are good at **topics** and bad at small words that change everything:

::stack Very similar questions, different answers
cols: Stored question | New question | What is different
{hot} Are you open on Saturday? | Are you open on Sunday? | the day
{hot} Trains from Bonn to Kiel | Trains from Kiel to Bonn | the direction
{hot} Can children take this pill? | Can adults take this pill? | the person
{hot} How do I open an account? | How do I close an account? | the opposite
::

So there is no safe limit for "near enough". Here is a small simulation. In 4 of 10 questions there really is a twin in the store, and twins are a little more similar than others:

```python
import numpy as np

rng = np.random.default_rng(1)
twin = rng.random(10_000) < 0.4                           # is there a real twin?
near = np.where(twin, rng.normal(0.93, 0.03, 10_000),     # similarity of the best match
                      rng.normal(0.80, 0.06, 10_000))
for limit in (0.80, 0.85, 0.90, 0.95):
    hit = near >= limit
    print(f"{limit:.2f}  from the cache {hit.mean():.0%}  wrong {(hit & ~twin).sum() / hit.sum():.0%}")
# 0.80  from the cache 69%  wrong 43%
# 0.85  from the cache 51%  wrong 23%
# 0.90  from the cache 36%  wrong 8%
# 0.95  from the cache 10%  wrong 4%
```

::curve A stricter limit: fewer wrong answers, but also fewer hits
x: limit for the similarity
y: in %
xr: 0.79, 0.96
yr: 0, 75
xt: 0.8=0.80, 0.85=0.85, 0.9=0.90, 0.95=0.95
yt: 0=0, 25=25, 50=50, 75=75
line from the cache [good]: 0.8 69, 0.85 51, 0.9 36, 0.95 10
line wrong hits [hot]: 0.8 43, 0.85 23, 0.9 8, 0.95 4
::

What helps: names, numbers, days and places must be **equal**, not only similar. A small model can check "is this the same question?". Research since 2025 (vCache) learns a separate limit for each stored question. And for medicine, money or law: no semantic cache at all.

## How long is an answer true?
::stack Three ways to throw away old answers
cols: Way | Example | Weak point
{tcp} By time (TTL) | weather: 10 minutes. Opening hours: 1 day | wrong until the time is over
{good} By event | the file "returns" changed: delete all answers made from it | you must note which pieces were used
{good} By version | the version stands in the key | old entries stay for a while, unused
::

With [RAG](rag.html) this is easy to forget: you replace the file, the index is new, but the answer cache still tells the old rule.

## Many ask at the same moment
An event starts, and 500 people ask the same question within one second. The answer is not in the cache yet, so 500 equal calls reach the model. Better: the first one calculates, the others wait for it (**single flight**).

::seq One call for two people
Anna | Ben | App | Model
0>2: Where is the entrance?
2>3: the only call
1>2: Where is the entrance?
2: the same key is running: wait
3>2: Gate 4
2+>1: Gate 4
2+>0: Gate 4
::

If you know the popular questions, you can also prepare their answers at night (**warming**).

## Is it worth it?
::bars Time until the answer is there (typical)
Exact cache | 1 to 2 ms | 2 | good
Semantic cache | 20 ms | 20 | good
Model, 300 tokens | 3,200 ms | 3200 | hot
::

The saving is the share of hits. With 20% hits you pay 20% less. So **measure first**: take the questions of last week, clean them, and count how many are the same.

::stack A good idea or not?
cols: Where | Cache the answer?
{good} Help pages, product questions, the same for all | yes
{warm} Long chats | hardly: the history makes every request new. Use the [prefix cache](prefix-caching.html)
{hot} "Where is **my** order?" | never for others. Better: cache only the search
{hot} "Write me a poem" | no, people want something new
::

> tip: Say it like this in an interview|"I would cache at several levels: embeddings, retrieval results, and full responses for common questions. The key includes model, prompt version, tenant and data version, so a change invalidates it. I start with exact matching, because a semantic cache can return a wrong answer when questions differ in one entity. If I use it, I calibrate the threshold on labelled pairs and require equal names and numbers. Prefix caching is separate: it saves prefill and never changes the output."

## The official words
| They say | It means |
| **False positive (false hit)** | The cache answers a question that only looks the same |
| **Cache stampede** | Many ask at the same moment for something that is not there yet |
| **Cache invalidation** | Throwing away answers that are no longer true |
| **Similarity threshold** | The limit for "near enough" |
| **Personalised response** | An answer for one person. It must not go to others |

!! An answer cache saves the whole work, but it can be wrong. A prefix cache saves only the reading, and is never wrong.
!! Everything that changes the answer belongs into the key: model, rules, customer, data.
!! Similar is not the same. "Open on Saturday" and "open on Sunday" are neighbours.

?? Why must the customer be part of the key?
Otherwise Ben could get an answer that was made with Anna's data.
?? What is the danger of a semantic cache?
Two questions can be very similar and still need different answers, because one name, number or day differs.
?? You replaced a file in your RAG system. What else must you do?
Throw away the cached answers that were made from the old file, or use the version of the data in the key.
?? What does single flight mean?
If the same question is already running, the others wait for this one result instead of starting their own calls.
?? Why does an answer cache rarely help in long chats?
The whole history is part of the request, so it is almost never the same as an earlier one.
