title: Latency or throughput: fast for one, or cheap for all?
sum: The big trade-off of every LLM service. More users in one batch make each token cheaper, and everybody a little slower. Where is the best point, and how do you find it?
words: throughput latency tradeoff batch size pareto frontier knee utilization queueing theory littles law concurrency capacity cost per token offline online batch api interactive slo operating point
---
You have one card. You can give it to a single user, who gets a very fast text. Or you let 200 people share it, and each one gets a slower text, but the price per person falls to a fraction. There is no setting that is best at both. This page shows how to choose.

> ex: The pizza oven|The oven needs 8 minutes, no matter if one pizza lies in it or eight. If you start it for every single guest, everybody is served quickly, but the energy per pizza is terrible. If you wait until eight orders are there, it is cheap, but the first guest waits long.

## One card, more and more users
We take the calculation of [the last but one lesson](memory-bound.html): Llama 3.1 8B on an H100, 2,000 tokens per user. One step gives **one token to every user** in the batch.

::stack What happens when more users share the card
cols: Users | One step | Speed for each user | All users together
{plain} 1 | 4.9 ms | 205 tokens/s | 205 tokens/s
{plain} 8 | 5.4 ms | 185 tokens/s | 1,476 tokens/s
{good} 32 | 7.3 ms | 137 tokens/s | 4,384 tokens/s
{good} 64 | 9.8 ms | 102 tokens/s | 6,531 tokens/s
{warm} 128 | 14.8 ms | 68 tokens/s | 8,643 tokens/s
{warm} 200 | 20.4 ms | 49 tokens/s | 9,785 tokens/s
::

Read the table slowly, because it holds the whole business of LLM services:

- From 1 to 32 users each user loses a third of their speed, but the card produces **21 times** more.
- From 128 to 200 users each user loses more than a quarter, and the card wins only 13 percent.

At the beginning sharing is nearly free. Later it costs more and more and brings less and less. (These are upper limits from the simple model. Real servers reach perhaps 60 to 80 percent.)

::curve Every point is a possible setting: you choose where to stand
x: tokens per second for each user (faster →)
y: tokens per second for the card
xr: 40, 210
yr: 0, 11000
xt: 50=50, 100=100, 150=150, 200=200
yt: 0=0, 5000=5000, 10000=10 000
line possible [hot]: 49 9785, 68 8643, 79 7924, 102 6531, 137 4384, 165 2645, 185 1476, 205 205
mark 49 9785 ar: 200 users: cheap
mark 102 6531 ar: 64 users: a good middle
mark 185 1476 ar: 8 users: fast
::

This curve is called the **Pareto front**. On the line you can only get better in one direction by getting worse in the other. A better engine, a better card or [fewer bits](quantization.html) move the **whole line** up and to the right. That is what "faster" really means.

## What it means in money
Suppose a card costs 3 dollars per hour:

::bars Dollars per million written tokens (3 dollars per card hour)
1 user | 4.07 $ | 4.07 | hot
8 users | 0.56 $ | 0.56 | warm
32 users | 0.19 $ | 0.19
64 users | 0.13 $ | 0.13 | good
200 users | 0.09 $ | 0.085 | good
::

The same card, the same model, and the price differs by a factor of 48. That is why nobody can offer a cheap API without big batches. More in [cost per token](cost-per-token.html).

## Which point is right? Ask the product
::flow From the promise to the setting
Promise, 50 ms per token:c@0,0 | Largest batch that keeps it:hl@1,0 | Users per card:s@2,0
Number of cards:ok@2,1 | Users at the busiest hour:c@1,1
Promise, 50 ms per token > Largest batch that keeps it
Largest batch that keeps it > Users per card
Users per card > Number of cards
Users at the busiest hour > Number of cards
::

You do not search for the best batch. You take the promise ([SLO](latency-measures.html)) and make the batch as big as the promise allows. If the promise is at most 15 ms per token, 128 users are allowed (14.8 ms).

::stack Different jobs, different points on the curve
cols: Job | Stand where? | Typical batch
{hot} Voice, code completion | far on the fast side | small
{good} Chat | in the middle | medium
{warm} Agents, long documents | in the middle, with good [prefix caching](prefix-caching.html) | medium
{tcp} Night jobs, data processing | far on the cheap side | as big as the memory allows
::

Many providers sell exactly this choice: a normal price, a higher price for more speed, and about half the price if you can wait up to a day (a **batch API**).

## The queue explodes near the limit
Can you use a card to 100 percent? No. Requests do not come evenly. Sometimes ten come in the same second. If the card is nearly full, there is no free time to work off the pile, and the queue grows.

::curve Waiting time in a simple queue: harmless for a long time, then a wall
x: how busy the server is, in percent
y: waiting time (1 = the time of one job)
xr: 0, 96
yr: 0, 20
xt: 0=0, 20=20, 40=40, 50=50, 60=60, 80=80, 95=95
yt: 0=0, 5=5, 10=10, 15=15, 20=20
line waiting [hot]: 0 0, 20 0.25, 40 0.67, 50 1, 60 1.5, 70 2.33, 80 4, 85 5.67, 90 9, 93 13.3, 95 19
mark 50 1 a: 50%: 1
mark 80 4 al: 80%: 4
mark 90 9 al: 90%: 9
mark 95 19 al: 95%: 19
::

From 50 to 80 percent the waiting time becomes four times longer. From 90 to 95 percent it doubles again. So plan with 60 to 80 percent at the busiest hour, and [add servers](autoscaling-routing.html) before the wall comes.

## Little's law: how many users are inside?
A simple rule that works for every shop, every bank and every server:

**users inside = arrivals per second × time that each one stays**

::flow 20 requests per second, each needs 8 seconds
20 new requests per second:c@0,0 | 160 users inside:hl@1,0 | 20 answers per second:ok@2,0
20 new requests per second > 160 users inside
160 users inside > 20 answers per second: after 8 s
::

160 users with 2,000 tokens each need 320,000 tokens of cache. Our card has [room for 427,500](kv-cache-size.html). It fits. And if the server becomes slower, each user stays longer, so more users are inside, so the server becomes even slower. That is how services collapse. A limit for the number of users inside prevents it.

```python
def inside(per_second, seconds):              # Little's law
    return per_second * seconds

def best_batch(limit_ms):                     # biggest batch that keeps the promise
    step = lambda u: 1000 * (16.06e9 + u * 2000 * 131_072) / 3.35e12
    return max(u for u in range(1, 214) if step(u) <= limit_ms)

print(inside(20, 8))                          # 160
print(best_batch(10), best_batch(15))         # 66 130
```

> tip: Say it like this in an interview|"Throughput and latency pull against each other, and the batch size is the lever. I fix the latency promise first, take the largest batch that keeps it, and get the number of cards from that. For offline jobs I drop the promise and fill the memory. And I plan with 70 percent load, because queues explode near 100."

## The official words
| They say | It means |
| **Pareto frontier** | The best points: more of one thing always costs some of the other |
| **Operating point** | The place on the curve where you run your server |
| **Saturation (knee)** | The place where the waiting suddenly grows |
| **Queueing theory** | The maths of waiting lines |
| **Online serving, offline inference** | Somebody is waiting for the answer, or nobody is |
| **Concurrency** | How many requests are inside at the same time |

!! Bigger batches give more tokens per card and cheaper tokens, but each user gets a slower text.
!! Take the latency promise first, then the largest batch that keeps it.
!! Users inside = arrivals per second × time inside. And near 100% load the queue explodes.

?? Why is sharing nearly free at the beginning?
The weights must be fetched anyway. More users only add their small caches.
?? What is a Pareto front?
The line of the best possible settings. On it you can win speed only by losing throughput, and the other way round.
?? 30 requests per second, each takes 10 seconds. How many are inside at the same time?
300.
?? Why should you not plan with 100% load?
Requests come unevenly. Near the limit the queue has no chance to become shorter again.
?? What makes the whole curve better, and not only another point on it?
A better engine, a better card, fewer bits, speculative decoding.
