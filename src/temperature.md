title: Temperature, top-k, top-p and their friends
sum: Six settings that every API has. You see with one small example what each of them does to the chances, and which values to take for which job.
words: temperature top-k top-p nucleus sampling min-p repetition penalty frequency penalty presence penalty seed max tokens logprobs creativity randomness parameters recipe
---
The model has given its scores, and one token must be [chosen](next-token.html). How brave may the choice be? Always the safest word, or sometimes a surprising one? You decide this with a few numbers.

> ex: Ordering in a restaurant|One person always takes the same dish. Another one chooses among the three favourites. A third one closes their eyes and points somewhere on the card. That is temperature 0, a small top-k, and a high temperature.

We use one example on the whole page: "Tomorrow it will be ..." The model gives five scores: sunny 2.0, cloudy 1.5, rainy 1.0, cold 0.5, purple −2.0.

## Temperature: stretch or squeeze the scores
All scores are **divided** by the temperature T before [softmax](softmax.html). A small T makes the distances larger, so the best word wins nearly always. A large T makes them smaller, so all words come closer together.

::matrix The chances in percent at four temperatures
[chance in %] heat max=90
cols: T 0.25, T 0.5, T 1, T 2
rows: sunny, cloudy, rainy, cold, purple
86.5, 64.4, 45.1, 33.4
11.7, 23.7, 27.4, 26.0
1.6, 8.7, 16.6, 20.3
0.2, 3.2, 10.1, 15.8
0.0, 0.0, 0.8, 4.5
note: T 1 leaves the chances as the model gave them.
::

::curve The chance of "sunny" and "purple" when the temperature rises
x: temperature
y: percent
xr: 0, 2
yr: 0, 100
xt: 0=0, 0.5=0.5, 1=1, 1.5=1.5, 2=2
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line sunny [good]: 0.02 100, 0.1 99.3, 0.25 86.5, 0.5 64.4, 0.75 52.2, 1 45.1, 1.5 37.5, 2 33.4
line purple [hot]: 0.02 0, 0.25 0, 0.5 0, 0.75 0.3, 1 0.8, 1.5 2.6, 2 4.5
::

With T = 2 every 22nd forecast is "purple". One such word can spoil a whole answer, because the model must continue from there. **T = 0** is a special case: dividing by zero is not possible, so the program simply takes the best token (greedy).

## Top-k and top-p: throw away the bad ones first
Instead of making bad words rarer you can forbid them.

- **Top-k**: only the k best tokens stay. The others get 0.
- **Top-p** (nucleus sampling): sort by chance and add up. Keep tokens until the sum reaches p. The number of tokens is different each time.

::matrix What stays at T = 1, and the new chances in percent
[all]
rows: sunny, cloudy, rainy, cold, purple
45.1
27.4
16.6
10.1
0.8
op or
[top-k 2]
62.2:ok
37.8:ok
0:dim
0:dim
0:dim
op or
[top-p 0.8]
50.6:ok
30.8:ok
18.6:ok
0:dim
0:dim
op or
[top-p 0.95]
45.5:ok
27.6:ok
16.7:ok
10.2:ok
0:dim
note: Top-p 0.8: 45.1 + 27.4 is only 72.5. With 16.6 it is 89.1, more than 80, so three tokens stay.
::

Why is top-p often better than top-k? Because it adapts. After "The capital of France is" one word has nearly everything, so only one stays. After "I like" hundreds of words are possible, so many stay. Top-k always keeps the same number.

::cells Top-p 0.9 keeps few words when the model is sure, and many when it is not
row Sure: Paris 97%:ok, Lyon:dim, the:dim, a:dim, now:dim
row Not sure: to 20%:ok, it 18%:ok, you 17%:ok, the 16%:ok, music 10%:ok, my 9%:ok
::

A younger cousin is **min-p**: keep every token that has at least, for example, 10% of the chance of the **best** one. It works well with high temperatures.

## Against repeating
Some models get stuck in the same phrases. Three settings push down tokens that were already used:

::stack Penalties
cols: Setting | What it does
{tcp} Presence penalty | A fixed deduction for every token that has appeared at least once
{ip} Frequency penalty | A deduction for **each** time it has appeared
{warm} Repetition penalty | The score is divided by a factor such as 1.1. Common in open models
::

> warn: Careful with code and data|A program needs the same words again and again: `return`, brackets, names. With a high penalty the code breaks. Leave the penalties at 0 for code, JSON and tables.

## The order inside a server
::steps From scores to one token in a typical server
Penalties | push down what was used before | on the scores
Forbidden tokens | for example everything that would break the JSON | [structured output](structured-output.html)
Temperature | divide all scores by T |
Top-k, top-p, min-p | cut off the tail |
Softmax and draw | with the seed of the random generator | one token
::

## Good values to start with
::stack Recipes
cols: Job | Temperature | Top-p | Why
{good} Extract data, classify | 0 | 1 | always the most likely answer
{good} Code | 0 to 0.3 | 0.95 | few surprises
{tcp} Questions about documents | 0.1 to 0.3 | 0.9 | stay close to the text
{app} Chat | 0.7 | 0.9 | natural, a bit varied
{warm} Ideas, stories | 0.9 to 1.1 | 0.95 | surprise is welcome
::

Change **one** of the two, temperature or top-p, not both at once. And look into the model card: thinking models are often tested with fixed values, and some APIs do not let you change the temperature for them.

## In Python
```python
import numpy as np

def choose(scores, T=1.0, top_k=0, top_p=1.0, rng=np.random.default_rng(0)):
    scores = np.array(scores, float)
    if T == 0:
        return int(scores.argmax())                  # greedy
    p = np.exp((scores - scores.max()) / T)
    p /= p.sum()
    order = np.argsort(-p)                           # best token first
    keep = np.ones(len(p), bool)
    if top_k:
        keep[order[top_k:]] = False
    before = np.cumsum(p[order]) - p[order]          # sum of all better tokens
    keep[order[before >= top_p]] = False
    p = np.where(keep, p, 0)
    return int(rng.choice(len(p), p=p / p.sum()))

words = ["sunny", "cloudy", "rainy", "cold", "purple"]
scores = [2.0, 1.5, 1.0, 0.5, -2.0]
print([words[choose(scores, T=0)] for _ in range(3)])        # sunny, sunny, sunny
print({words[choose(scores, top_p=0.8)] for _ in range(500)})  # never cold, never purple
```

## How sure was the model?
Many APIs can also give back the chance of every chosen token, as a **logprob**: the logarithm of the chance. 0 means 100%, and the more negative, the less sure.

::bars Reading logprobs
0 | 100% | 100 | good
-0.1 | 90% | 90 | good
-0.7 | 50% | 50 | warm
-2.3 | 10% | 10 | hot
-4.6 | 1% | 1 | hot
::

Why logarithms? The chance of a whole text is the product of many chances, a number with hundreds of zeros. Logarithms can simply be added. A practical use: you let a model sort letters into "complaint" or "praise". If the logprob of its answer is −0.01, take it. If it is −0.7, the model is torn between both, and a person should look.

> tip: Temperature is not truth|A low temperature does not make a model more correct. If its best word is wrong, it will say the wrong word every time, with great calm.

## The official words
| They say | It means |
| **Sampling parameters** | Temperature, top-p, top-k and the penalties together |
| **Randomness** | How much is left to chance |
| **Deterministic** | The same input always gives the same output |
| **Logit bias** | A number added to the score of one token, to push it or to forbid it |

!! Temperature divides the scores before softmax: low is safe, high is brave, zero means greedy.
!! Top-k keeps a fixed number of tokens, top-p keeps as many as are needed to reach the sum p.
!! These settings change how a token is chosen, not what the model knows.

?? What happens to the chances at temperature 1?
Nothing. They stay as the model gave them.
?? Chances: 50%, 30%, 15%, 5%. What stays with top-p 0.75?
The first two: 50% is not enough, 80% is.
?? Why is top-p more flexible than top-k?
It keeps few tokens when the model is sure and many when it is not.
?? You extract dates from letters as JSON. Which temperature?
0. You want the most likely answer and no variety.
?? Can a wrong fact be cured with temperature 0?
No. The model then says its most likely answer every time, also if it is wrong.
