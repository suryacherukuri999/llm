title: Residuals and norms: how 80 blocks in a row can work
sum: Two small helpers make deep models possible. The residual path carries every vector safely past each block. The norm keeps the numbers at a healthy size.
words: residual connection skip connection layer norm rmsnorm normalization pre-norm post-norm vanishing exploding gradient residual stream highway deep network stability batch norm batchnorm batch normalization layer norm vs batch norm
---
A large model has 32, 61 or 80 blocks in a row. If you simply put networks one after the other, two things go wrong: information gets lost, and numbers become huge or tiny. Two small ideas solve it. They have almost no parameters, but without them no deep model could learn.

> ex: Notes in the margin|A text goes through 80 editors. If each one writes the whole text again, little is left of the first version. It is better if everyone gets the original and only adds notes in the margin. That is a residual connection.

## Idea 1: add, do not replace
Each part of a block calculates only a **change**. This change is added to the vector that came in: new = old + change.

::arch One transformer block: two parts, and a path around each of them
Vector comes in | c |
Norm | s | bring numbers to a normal size
Attention | hl | what can I learn from the others?
+ | add | old + change
Norm | s |
Feed-forward | hl | what do I make of it?
+ | add | old + change
Vector goes out | ok | same length as before
skip 2-4: unchanged
skip 5-7: unchanged
::

The path around is called a **residual connection** or skip connection. The vector that runs through all blocks like a river is the **residual stream**. Each block reads from it and writes a little into it.

::cells One token on its way: every block adds something (three of 4,096 numbers)
row Start: 0.7, 0.2, -0.3
row After block 1: 0.8:warm, 0.2, -0.1:warm
row After block 2: 0.8, 0.9:warm, -0.1
row After block 32: 1.4:ok, 0.7:ok, 2.6:ok
note: The first vector is still inside, with 32 changes on top.
::

## Why this is needed for learning
In training a signal goes backwards through all blocks and tells each weight how to change. Without the path around, it is multiplied in each block. If each block lets only 90% pass:

::bars What is left of the learning signal at the first block
Without residual path, 32 blocks | 3.4% | 3.4 | hot
Without residual path, 64 blocks | 0.1% | 0.1 | hot
With residual path | nearly all of it | 100 | good
::

With the path around, the signal has a free road to the first block. This idea (2015, from image recognition) is the reason why networks can have hundreds of layers.

## Idea 2: keep the numbers at a normal size
Adding again and again makes numbers grow. A test with 32 random blocks shows it:

::curve Typical size of the numbers after each block (test with random blocks)
x: block
y: size (steps of ×10)
xr: 0, 32
yr: 0.5, 20000000
xt: 0=0, 8=8, 16=16, 24=24, 32=32
yt: 1=1, 100=100, 10000=10 000, 1000000=1 million
ylog
line without norm [hot]: 0 1, 4 7.1, 8 53, 12 339, 16 2510, 20 17900, 24 127000, 28 835000, 32 6550000
line with norm [good]: 0 1, 4 3, 8 3.8, 12 4.7, 16 5.6, 20 6.3, 24 6.8, 28 6.9, 32 7.4
::

A **norm** fixes this. Before each part the vector is brought to a normal size. The usual one today is **RMSNorm**: divide all numbers by their typical size.

::steps RMSNorm of the vector (3, −4, 12, 0)
Square every number | 9, 16, 144, 0 | no more minus signs
Take the mean | 169 / 4 | 42.25
Take the root | √42.25 | 6.5 is the typical size
Divide by it | 3 / 6.5, −4 / 6.5, 12 / 6.5, 0 | (0.46, −0.62, 1.85, 0)
::

After that each place is multiplied by one learned number, so the model can make some places louder. For Llama 3.1 8B this is 4,096 numbers per norm: nothing compared with the rest.

::stack Two norms that you should know
cols: | LayerNorm | RMSNorm
{plain} Step 1 | subtract the mean | (left out)
{plain} Step 2 | divide by the spread | divide by the typical size
{plain} (3, −4, 12, 0) becomes | (0.04, −1.15, 1.57, −0.47) | (0.46, −0.62, 1.85, 0)
{plain} Used in | GPT-2, BERT | Llama, Qwen, DeepSeek, Gemma
{plain} Why | the first idea | a bit cheaper, equally good
::

### And batch norm?
In image networks you meet a third one, **batch norm**. It asks: how large is this place in **all** examples of the batch?

::matrix Which numbers are measured together?
[batch norm]
rows: Anna's token, Ben's token, Cara's token
3:hot, −4, 12
1:hot, 5, −2
6:hot, 0, 4
op or
[LayerNorm, RMSNorm]
rows: Anna's token, Ben's token, Cara's token
3:ok, −4:ok, 12:ok
1, 5, −2
6, 0, 4
note: Left: one place, all users. Right: one token, all of its places.
::

For language models that would be bad. Texts have different lengths, a batch can be a single user, and Anna's answer must not depend on Ben's text. LayerNorm and RMSNorm look at one token alone, so they do the same in training and in inference.

## Before or after?
The first transformer had the norm **after** adding (post-norm). Then the river itself is changed in every block, and deep models learn badly. Today the norm stands **before** each part (pre-norm), on the side road. The main road stays free.

::flow Pre-norm: the norm is on the side road, the main road is free
old vector:c@0,1 | Norm:s@1,0 | Attention:hl@2,0 | old + change:ok@3,1
old vector > Norm
Norm > Attention
Attention > old + change
old vector > old + change: main road
::

> note: Newer details|Some models of 2025 and 2026 also normalise the queries and keys before comparing them (QK-norm), for example Qwen3 and Gemma 3. It keeps the attention scores from becoming too large in training. For inference it changes hardly anything.

## In Python
```python
import numpy as np

def rms_norm(x, scale=1.0):
    return scale * x / np.sqrt(np.mean(x ** 2) + 1e-6)

print(rms_norm(np.array([3.0, -4, 12, 0])).round(2))     # [ 0.46 -0.62  1.85  0.  ]

def block(x, attention, feed_forward):
    x = x + attention(rms_norm(x))          # meeting, then add
    x = x + feed_forward(rms_norm(x))       # desk, then add
    return x
```
These two lines are a complete transformer block. If you can write them from memory and explain each word, you have understood the architecture.

## The official words
| They say | It means |
| **Layer normalization (LayerNorm)** | Brings the numbers of each token to a normal size |
| **Gradient flow** | Thanks to the shortcuts the learning signal reaches the first blocks |
| **Training stability** | The loss falls calmly and does not explode |

!! Each part of a block adds a change to the vector instead of replacing it. This residual path keeps information and lets the learning signal flow.
!! RMSNorm divides a vector by its typical size, so numbers neither explode nor vanish over many blocks.
!! Modern models use pre-norm: the norm stands on the side road before attention and before the feed-forward part.

?? Why do transformers use LayerNorm or RMSNorm and not batch norm?
Batch norm mixes the numbers of all texts in the batch. Texts have different lengths, and an answer must not depend on the other users.
?? What happens to the learning signal without residual connections?
It is multiplied in each block and becomes tiny, so the first blocks learn almost nothing.
?? What is the difference between LayerNorm and RMSNorm?
LayerNorm also subtracts the mean. RMSNorm only divides by the typical size, which is cheaper.
?? What is the residual stream?
The vector of a token that runs through all blocks, and to which each block adds its result.
?? Where does the norm stand in a modern block?
Before attention and before the feed-forward part (pre-norm), not on the main path.
