title: LLM gateway: one door to many models
sum: Several apps, several models, several providers. A gateway in the middle chooses the model, counts tokens, limits teams, and jumps to a backup when something breaks. How each of these works.
words: llm gateway ai gateway model router routing cascade routellm frugalgpt fallback retry circuit breaker rate limit tokens per minute quota virtual key budget litellm envoy kong openrouter chargeback retry storm failover fail open fail closed
---
A company soon has more than one model: a small one on its own cards, a large one from a provider, a third one for pictures. And more than one app that uses them. If every app talks to every model directly, each one needs keys, limits, repeats and cost lists of its own. An **LLM gateway** is one small service in the middle that does this once for all.

> ex: The reception of a hospital|You do not run from doctor to doctor. At the reception somebody checks your card, looks at your problem and sends you to the right room. If a doctor is ill today, you go to another one, and you hardly notice.

::flow One address for all
Help chat:c@0,0 | Mail app:c@0,1 | Code helper:c@0,2
Gateway:hl@1,1
Own servers, 8B:s@2,0 | Provider A, large:x@2,1 | Provider B, large:x@2,2
Tokens and cost:db@1,2
Help chat > Gateway
Mail app > Gateway
Code helper > Gateway
Gateway > Own servers, 8B
Gateway > Provider A, large
Gateway > Provider B, large
Gateway > Tokens and cost
::

All of them speak the same language to the gateway, usually the form of the OpenAI API. So changing the model is one line in a file, not a change in each app.

::steps What happens to one request (all together a few milliseconds)
Who are you? | the key of the app, not of the provider | wrong key: stop
Are you allowed? | model, rights, limits | over the limit: 429
Known already? | [answer cache](answer-caching.html) | hit: finished
Which model? | by rule or by a small classifier | routing
Reserve tokens | prompt + longest possible answer | counts at once
Call | with a time limit, else the next one | fallback
Count | real tokens, time, cost, for this team | give the rest back
::

## Which model for which question?
A large model may cost ten times as much as a small one. But most questions are easy. **Routing** sends each question to the cheapest model that is good enough.

::stack Three ways to choose
cols: Way | How | Weak point
{tcp} By task | "mail subject" goes always to the small one | somebody must know the tasks
{app} By classifier | a tiny model reads the question and guesses how hard it is | wrong guesses, must be [tested](evaluation.html)
{good} Cascade | small model first. Not sure? Then the large one | hard questions wait twice
::

::bars Cost of 100 questions, if the small model solves 70 (small = 1, large = 10)
Always the large one | 1,000 | 1000 | hot
Cascade (100 small, 30 large) | 400 | 400 | warm
Perfect choice (70 + 30) | 370 | 370 | good
::

How does a cascade know that the small answer is bad? By a check that costs little: does the code pass its tests, is the form right, are the sources quoted, do two tries agree? "Are you sure?" is a weak check, small models are often sure and wrong. Papers such as FrugalGPT (2023) and RouteLLM (2024) report savings of half the cost and more at the same quality. Test it with **your** questions.

## When something breaks
Models are down sometimes, or full. What to do depends on the **kind** of error:

::stack The error decides
cols: Answer of the model | Meaning | What the gateway does
{hot} 400 | your request is wrong or too long | stop. It would fail everywhere
{hot} 401, 403 | key wrong or no right | stop and wake somebody
{warm} 429 | too many requests | wait as long as the answer says, or take another provider
{warm} 500, 503 | broken or overloaded | another copy, then another provider
{warm} No first token after some seconds | hangs | the same
::

Repeats have a dark side. If three layers each try three times, one click becomes 27 calls, exactly when the server is already too full:

::bars One click, three layers, three tries each (retry storm)
The app | 3 calls | 3 | good
The app and the gateway | 9 calls | 9 | warm
The app, the gateway and the client library | 27 calls | 27 | hot
::

So: only **one** layer repeats, with growing pauses and a bit of chance in them, and never longer than the user would wait.

### The fuse
If a provider is down, it makes no sense to ask it again for each request and wait each time. A **circuit breaker** works like a fuse: after some failures it switches off, and from time to time it lets one try through. In books the three states are called **closed** (requests flow, like current), **open** (stopped) and **half-open** (one try).

```python
class Breaker:
    """After 3 failures in a row this provider is left alone for 20 seconds."""
    def __init__(self, limit=3, pause=20):
        self.limit, self.pause, self.fails, self.until = limit, pause, 0, 0

    def note(self, ok, now):
        self.fails = 0 if ok else self.fails + 1
        if self.fails >= self.limit:
            self.until = now + self.pause

RETRY = {429, 500, 503}                                # 400 or 401 would fail everywhere

def call(question, chain, now):
    for name, provider, breaker in chain:
        if now < breaker.until:
            continue                                   # known to be down: do not even try
        status, text = provider(question, now)
        breaker.note(status == 200, now)
        if status == 200:
            return name, text
        if status not in RETRY:
            return name, f"error {status}"             # our own mistake, stop here
    return "nobody", "please try again later"

tries = []
def ours(question, now):                               # down from second 10 to 59
    tries.append(now)
    return (503, "") if 10 <= now < 60 else (200, "hello")
def backup(question, now):
    return 200, "hello"

chain = [("ours", ours, Breaker()), ("backup", backup, Breaker())]
who = [call("hi", chain, second)[0] for second in range(90)]       # one request per second
print(who.count("ours"), who.count("backup"), who.count("nobody"))   # 28 62 0
print([t for t in tries if 10 <= t < 60])              # [10, 11, 12, 32, 52]: 5 tries, not 50
```

::lanes The same minute as a picture
x: 0, 10 s, 20 s, 30 s, 40 s, 50 s, 60 s, 70 s, 80 s, 90 s
lane Our servers :: 0-1 up:ok; 1-6 down:hot; 6-9 up:ok
lane Fuse :: 0-1.2 on:ok; 1.2-7.2 off, one try every 20 s:warm; 7.2-9 on:ok
lane Answers from :: 0-1 ours:ok; 1-7.2 the backup:cool; 7.2-9 ours:ok
::

### Before or after the first word
::seq A backup is invisible only at the beginning
User | Gateway | Model 1 | Model 2
0>1: question
1>2: question
2x>1: error, nothing written yet
1>3: the same question
3+>0: The answer is ...
--- but in the middle of an answer:
2=>0: The answer is 4
2x>1: broken
1: cannot simply go on: model 2 would write other words
::

After the first [streamed](streaming.html) word there are only two honest ways: say that the answer was interrupted, or start it again visibly.

## Limits must count tokens
100 requests per minute, is that much? With 200 tokens each it is nothing. With 100,000 tokens each it fills several cards. So limits count **tokens per minute** and money per month. But the length of the answer is not known before. The gateway reserves the worst case and corrects it afterwards:

::mem A team with 100,000 tokens per minute
unit: thousand
max: 100
bar Before :: 60 used:cool; 40 free:gap
bar New request: 20 to read, up to 8 to write :: 60 used:cool; 28 reserved:warm; 12 free:gap
bar The answer had only 2 :: 82 used:cool; 18 free:gap
::

Without reserving, ten large requests could arrive in the same second, and each one would see 40 free.

::note One line in the usage table
team: mail, app: replies, key: ...8f2 || who pays
model: llama-3.1-8b, route: small || what was chosen, and why
tokens: 2,140 read, 1,500 of them cached, 210 written || from the real answer, not guessed
first token 0.21 s, total 2.4 s || for [monitoring](monitoring.html)
cost: 0.0004 dollars || price list of this day
::

The texts themselves are not in this table. Whether questions and answers are stored at all is a decision about private data, made for each team.

## The door must not become the problem
Every request passes through it. So it runs in several copies, keeps no state in one of them, and remembers keys and rules for some minutes if its own database is down. Decide before what happens when a part fails: limits may stay **open** for a while (people can work, you count later), but rights must stay **closed**.

> note: Buy or build?|Ready open source gateways are for example LiteLLM and Envoy AI Gateway. Behind it you still need the [load balancer](autoscaling-routing.html) for your own servers. The gateway chooses the **model**, the balancer chooses the **copy** with the right prefix cache.

> tip: Say it like this in an interview|"The gateway gives one API for all models and handles auth, quotas, routing, fallback and cost tracking. I classify errors: 4xx do not retry, 429 honours the retry-after header, 5xx and timeouts go to the next provider, with a circuit breaker and one retry budget. Fallback is only transparent before the first token. Limits are in tokens: I reserve prompt plus max output and settle with the real usage. Routing starts with simple rules and is checked with an evaluation set."

## The official words
| They say | It means |
| **Rate limiting** | So many requests or tokens per minute, and not more |
| **Failover** | The backup takes over |
| **Virtual key** | The key that the gateway gives to one app or team |
| **Chargeback** | Every team pays for its own tokens |
| **Exponential backoff, jitter** | The pauses get longer and longer, with a bit of chance in them |

!! A gateway is one address for all models: keys, limits, choice, backup and costs in one place.
!! The kind of error decides: some errors need a stop, some a pause, some another model.
!! Count tokens, not requests. Reserve the worst case and give the rest back.

?? Why does a 400 error not go to the next provider?
The request itself is wrong, for example too long. It would fail there too.
?? What does a circuit breaker do?
After some failures it stops asking a broken provider for a while. In the example 5 tries reached it instead of 50.
?? When does a cascade not pay?
When the small model fails often, or when users cannot wait for two models one after the other.
?? Why must tokens be reserved before the call?
The length of the answer is unknown, and many requests can arrive at the same moment. Without reserving, all of them would see the same free room.
?? What is the difference between a gateway and the load balancer of a model?
The gateway chooses which model or provider answers. The balancer chooses which copy of this one model.
