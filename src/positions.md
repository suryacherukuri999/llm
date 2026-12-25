title: Positional encoding: how a model knows the order of words
sum: "Dog bites man" and "man bites dog" have the same words. The attention part alone cannot tell them apart. So the model must be told where each token stands. Here are the four ways to do it.
words: positional encoding position embedding sinusoidal learned absolute relative alibi order of words sequence permutation nope transformer
---
Each token is now a [vector](embeddings.html). But a vector says only **what** the word is, not **where** it stands. For people that sounds strange, because we read from left to right. A transformer looks at all tokens at the same time. Without help it has no idea of first and last.

> ex: A book that fell on the floor|The pages lie everywhere. Every page is still there, every word is right, but the story is gone. If the pages have numbers, you can put it together again. Position information is the page number of a token.

## The problem, shown with numbers
We gave a tiny attention step the same three words in two orders. The output for "dog" was **exactly** the same in both sentences.

::cells Without positions, a sentence is only a bag of words
row Sentence 1: dog, bites, man
row Result 1: 5.1:hot, 2.7, 0.4
row Sentence 2: man, bites, dog
row Result 2: 0.4, 2.7, 5.1:hot
note: One number stands for each output vector. "Dog" gets the same result as first and as last word.
::

But who bites and who is bitten makes a big difference. So the place must get into the numbers.

::stack Four ways to say where a token stands
cols: Way | Idea | Used by
{plain} **Learned** | A second table: one row for place 0, one for place 1 ... | GPT-2, BERT
{plain} **Waves** (sinusoidal) | Fixed pattern of sine and cosine, nothing to learn | the first transformer (2017)
{warm} **ALiBi** | No numbers added. Far tokens simply get lower scores | BLOOM, MPT
{good} **RoPE** | Turn the vectors by an angle that depends on the place | Llama, Qwen, DeepSeek, Gemma, gpt-oss
::

## Way 1: a table of places
The simplest idea. The model learns one vector for each place and adds it to the vector of the token.

::matrix Token vector + place vector (invented numbers)
[token "dog"]
0.9
0.1
0.4
op +
[place 2]
-0.2:cool
0.3:cool
0.1:cool
op =
["dog" on place 2]
0.7:hot
0.4:hot
0.5:hot
::

GPT-2 has a table with 1,024 rows for this. That is its hard limit: for token number 1,025 there is no row. And the model learns nothing about "three words before", because places 7 and 10 have nothing to do with places 107 and 110.

## Way 2: waves
The first transformer used a pattern instead of a learned table. Imagine a car's mileage counter: the last digit changes all the time, the first one very seldom. Here the digits are waves. The first numbers swing quickly from place to place, the later ones slowly.

::matrix The wave pattern for the first six places (8 numbers per place)
[position vector] heat2 max=1
cols: 1, 2, 3, 4, 5, 6, 7, 8
rows: place 0, place 1, place 2, place 3, place 4, place 5
0.00, 1.00, 0.00, 1.00, 0.00, 1.00, 0.00, 1.00
0.84, 0.54, 0.10, 1.00, 0.01, 1.00, 0.00, 1.00
0.91, -0.42, 0.20, 0.98, 0.02, 1.00, 0.00, 1.00
0.14, -0.99, 0.30, 0.96, 0.03, 1.00, 0.00, 1.00
-0.76, -0.65, 0.39, 0.92, 0.04, 1.00, 0.00, 1.00
-0.96, 0.28, 0.48, 0.88, 0.05, 1.00, 0.00, 1.00
note: Blue is positive, brown is negative. No two rows are equal, so every place can be recognised.
::

::curve The same waves as curves: number 1 is quick, number 3 is slow
x: place in the text
y: value
xr: 0, 40
yr: -1.2, 1.4
xt: 0=0, 10=10, 20=20, 30=30, 40=40
yt: -1=-1, 0=0, 1=1
fn number 1 [hot]: sin
line number 3 [good]: 0 0, 4 0.389, 8 0.717, 12 0.932, 16 1, 20 0.909, 24 0.675, 28 0.335, 32 -0.058, 36 -0.443, 40 -0.757
::

Nothing must be learned, and there is a pattern for every place. Still, models trained this way got clearly worse when a text was longer than the texts in training.

## What a model really needs: the distance
For language the exact place hardly matters. "The adjective stands **one word before** the noun" is true on page 1 and on page 90. So the newer ways describe the **distance** between two tokens.

::arcs What counts is the distance, not the page number
words: the, small, red, car, stops
from 3: 0 0.05, 1 0.15, 2 0.62 hot, 3 0.18
label: "red" helps "car" because it stands right before it, wherever in the text
::

## Way 3: ALiBi, a fine for distance
**ALiBi** changes nothing in the vectors. When a token looks at others, each score gets a fine: the farther away, the more is taken off.

::matrix ALiBi: the fine for looking back (step 0.5)
[score before]
cols: 4 back, 3 back, 2 back, 1 back, itself
2.0, 2.0, 2.0, 2.0, 2.0
op −
[fine]
cols: 4 back, 3 back, 2 back, 1 back, itself
2.0:warm, 1.5:warm, 1.0:warm, 0.5:warm, 0:warm
br
op =
[score after] heat max=2
cols: 4 back, 3 back, 2 back, 1 back, itself
0.0, 0.5, 1.0, 1.5, 2.0
::

Very simple, and it works for longer texts than in training. But far tokens can hardly win any more, even if they are important.

## Way 4: RoPE, turning the vectors
**RoPE** (rotary position embedding, 2021) turns each vector a bit more for each place. When two turned vectors are compared, only the difference of their places is left. It needs no table, it describes distances, and it can be stretched for longer texts. Nearly all open models use it in 2026. It has [its own lesson](rope.html).

## Prove it yourself
```python
import numpy as np
rng = np.random.default_rng(0)
word = {w: rng.normal(size=4) for w in ("dog", "bites", "man")}
Wq, Wk, Wv = (rng.normal(size=(4, 4)) for _ in range(3))

def attention(x):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    s = np.exp(q @ k.T / 2)
    return s / s.sum(axis=1, keepdims=True) @ v

def run(sentence, place=0.0):
    x = np.array([word[w] for w in sentence.split()])
    x = x + place * np.arange(len(x))[:, None]      # the simplest place signal
    return attention(x)

print(np.allclose(run("dog bites man")[0], run("man bites dog")[2]))            # True
print(np.allclose(run("dog bites man", 0.3)[0], run("man bites dog", 0.3)[2]))  # False
```
The first line says: without a place signal "dog" is the same in both sentences. The second line says: with it, the model can see the difference.

## The official words
| They say | It means |
| **Absolute position, relative position** | The number of the place, or the distance between two words |
| **Permutation equivariant** | Shuffle the words, and attention gives the same results, only shuffled |
| **NoPE (no positional encoding)** | A model without positions. The mask alone already gives a small hint |

!! Attention alone treats a text as a set of tokens. Without position information word order is lost.
!! A learned position table has a hard limit: no row, no place. GPT-2 stops at 1,024 tokens.
!! Modern models encode the distance between tokens, most of them with RoPE.

?? Why does a transformer need position information, but a person reading does not?
A person reads one word after the other. The transformer looks at all tokens at once, so the order must be written into the numbers.
?? What is the hard limit of a learned position table?
Its number of rows. A place without a row cannot be used.
?? What is the advantage of describing distances?
A rule such as "one word before" is learned once and works everywhere in the text.
?? How does ALiBi work in one sentence?
It lowers the score of a token the farther away it is.
?? Which way do most open models use today?
RoPE: the query and key vectors are turned by an angle that depends on the place.
