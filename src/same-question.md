title: Why the same question gets different answers
sum: Even at temperature 0 a model can answer differently. The reason is surprising: the other people on the server. You learn where the differences come from and how to get repeatable results.
words: nondeterminism reproducibility deterministic seed temperature zero batch invariance floating point associativity rounding same answer twice evaluation testing
---
You ask the same question twice and get two texts. Often that is wanted. But for tests, for a bug report or for a scientific result you need the same answer again. "Then set the temperature to 0" is only half of the truth, and interviewers like to ask about the other half.

> ex: Adding a long bill|You add a hundred prices from top to bottom and round after each step. A friend adds them from bottom to top. Both did it right, and still the results differ by one cent. Computers do the same with long sums.

## Four reasons, from obvious to hidden
::stack Where differences come from
cols: Reason | How much | Can you stop it?
{hot} The choice is random (sampling) | large | Yes: temperature 0 or a fixed seed
{warm} The maker changed the model | large | Yes: use a fixed version, not "latest"
{tcp} The prompt is not really the same | medium | Yes: look for dates, names and the order of documents
{app} Rounding in long sums | tiny, but it can tip a choice | Only with a special mode
::

## Reason 1: the dice
With a temperature above 0 a token is [drawn by chance](temperature.html). A **seed** is the start number of the random generator. Same seed, same dice. But only as long as the chances themselves are exactly the same.

::seq The seed fixes the dice, not the whole result
You | Server
0>1: question, temperature 0.8, seed 42
1>0: answer A
0>1: the same, seed 42
1+>0: answer A, usually
0>1: the same, seed 43
1>0: answer B
::

## Reason 4: rounding, and the other people
Computers round after every step. So with decimal numbers (a + b) + c is not always a + (b + c).

::matrix 0.1 + 100 million − 100 million, in 32 bit numbers
[order 1]
rows: first, then
0.1 + 100000000 = 100000000:hot
100000000 − 100000000 = 0:hot
op or
[order 2]
rows: first, then
100000000 − 100000000 = 0:ok
0.1 + 0 = 0.1:ok
note: The small number is lost, or not, only because of the order.
::

A model adds up billions of numbers. And the **order** depends on how many requests are calculated together. For 1 request the card cuts the work into other pieces than for 30 requests. Other pieces, other order, other last digit.

::flow Why your answer depends on other people
Your question:c@0,0 | A batch with 3 others:s@1,0 | Sum in order A:p@2,0 | 12.4713:ok@3,0
Your question#2:c@0,1 | A batch with 29 others:s@1,1 | Sum in order B:p@2,1 | 12.4714:bad@3,1
Your question > A batch with 3 others
A batch with 3 others > Sum in order A
Sum in order A > 12.4713
Your question#2 > A batch with 29 others
A batch with 29 others > Sum in order B
Sum in order B > 12.4714
::

A difference in the last digit does not matter, until two words have nearly the same score. Then the winner changes. And because every later token depends on it, the texts go different ways from there.

::cells One tiny difference, two texts
row Run 1: The:dim, soup:dim, was:dim, too 12.4714:ok, hot:ok, .:ok
row Run 2: The:dim, soup:dim, was:dim, very 12.4714:hot, good:hot, .:hot
note: In run 1 "very" had 12.4713, in run 2 it had 12.4714 and won.
::

How often does it happen? In 2025 the company Thinking Machines asked a large open model (Qwen3-235B) the same question 1,000 times at temperature 0, with answers of 1,000 tokens.

::bars 1,000 times the same question at temperature 0
Different answers | 80 | 80 | hot
The most common answer came | 78 times | 78
With special calculating programs | 1 answer | 1 | good
::

> note: A common wrong answer|Many people say: "GPU cores finish in random order, that is why." For the normal steps of a language model this is not the reason. Each step gives the same result again **if the batch is the same**. It is the changing batch that makes the difference.

## How to get the same answer again
::steps From simple to strict
Fix what you can | temperature 0 or a seed, fixed model version, exactly the same prompt | enough for most apps
Test for meaning, not for letters | compare the result or the JSON, not the exact text | good for tests
Save the answer | an [answer cache](answer-caching.html) gives the same text again, and it is cheaper | simple and strong
Run it yourself, one request at a time | always the same batch: 1 | slow and expensive
Use a batch-invariant mode | the server always adds up in the same order. vLLM has a switch for it | costs some speed
::

## Try it
```python
import numpy as np

f = np.float32
a, b, c = f(0.1), f(1e8), f(-1e8)
print((a + b) + c, a + (b + c))           # 0.0 0.1

numbers = np.random.default_rng(0).normal(size=1000).astype(f)
forward = backward = f(0)
for x in numbers:
    forward = f(forward + x)
for x in numbers[::-1]:
    backward = f(backward + x)
print(forward, backward)                  # -48.028275 -48.028236
```

## Where it really matters
- **Tests**: a test that compares texts letter by letter will fail from time to time. Compare the meaning.
- **[Evaluation](evaluation.html)**: run it several times and show the spread, not only one number.
- **Training with rewards**: if the model answers a bit differently when it is used and when it is trained, learning gets unstable. This is why people built batch-invariant modes.
- **Laws and money**: save the full answer and the version of the model for every decision.

## The official words
| They say | It means |
| **Nondeterminism** | The same input can give different outputs |
| **Reproducibility** | Another day, another machine, the same result |
| **Associativity** | (a + b) + c = a + (b + c). Rounded numbers break this rule |
| **Batch invariance** | The answer does not depend on who else is in the batch |

!! Temperature 0 removes the dice, but not the rounding differences.
!! The order of additions depends on the batch, and the batch depends on the other users.
!! For repeatable systems, fix the version and prompt, compare meaning instead of letters, and cache answers.

?? Why can temperature 0 give two different answers?
Sums are rounded in another order when the batch has another size. If two tokens have nearly the same score, the winner can change.
?? What does a seed do?
It fixes the start of the random generator, so the same dice are thrown again.
?? One token is different. Why is the whole rest of the text different too?
Every later token depends on all tokens before it.
?? How would you test an app that uses a model?
Compare the meaning or the data in the answer, not the exact letters, and run important tests several times.
?? What does "batch-invariant" mean?
The result of a request does not depend on how many other requests are calculated together with it.
