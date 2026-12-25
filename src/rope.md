title: RoPE: turning vectors like the hands of a clock
sum: Nearly every open model marks positions by turning small pairs of numbers, a bit more for each place. When two tokens are compared, only their distance is left. You will also see how a model is stretched from 8,000 to 128,000 tokens.
words: rope rotary position embedding rotation theta base frequency yarn ntk position interpolation context extension scaling long context angle pairs llama qwen
---
In the [last lesson](positions.html) you saw the wish: the model should feel the **distance** between two tokens, not the page number. RoPE does this with one elegant trick from school geometry: turning an arrow. The name means **rotary position embedding**.

> ex: Two people with the same watch|Anna started her stopwatch at 10:00, Ben at 10:20. If you look at both watches at any moment, the hands differ by 20 minutes. At noon, in the evening, always. You never need to know the real time to see who is ahead, and by how much.

## Turn the arrow a bit for each place
Take two numbers of a vector. They are an arrow on paper. A token at place 0 keeps it as it is. At place 1 it is turned by 30 degrees, at place 2 by 60, at place 3 by 90.

::vec The same arrow on the places 0, 1, 2 and 3
range: -0.4,1.35,-0.25,1.25
px: 330
nogrid
circle 1
v 1 0 [hot] a: place 0
v 0.866 0.5 [warm] r: place 1
v 0.5 0.866 [good] ar: place 2
v 0 1 [cool] a: place 3
::

The length stays the same. So nothing about the meaning gets lost, only the direction has a new part.

## Why this gives the distance
Attention compares two vectors by [dot product](vectors.html): the query of the token that looks, and the key of the token that is looked at. **Both** are turned by their own place. For the dot product only the **angle between them** counts. And that depends only on the difference of the places.

::vec Places 2 and 0, or 102 and 100: the angle between the arrows is the same
range: -0.7,1.4,-0.25,1.25
px: 330
nogrid
v 1 0 [cool] a: key at 100
v 0.5 0.866 [hot] a: query at 102
arc 1 0 0.5 0.866 0.45: 60°
::

::cells How well two equal arrows still fit, if each place turns by 30 degrees
row Distance: 0:dim, 1:dim, 2:dim, 3:dim, 4:dim, 5:dim, 6:dim
row Dot product: 1.00:ok, 0.87:ok, 0.50, 0.00, -0.50:warm, -0.87:hot, -1.00:hot
note: It makes no difference whether these are places 0 to 6 or 5,000 to 5,006.
::

## One hand is not enough
With 30 degrees per place the arrow is back at the start after 12 places. Then distance 12 looks like distance 0. A clock has the same problem, and it solves it with several hands: one is quick, one is slow.

A vector has many numbers, so RoPE cuts it into pairs. Each pair is one hand with its own speed.

::cells Eight numbers are four hands (Llama 3.1 has 128 numbers per head, so 64 hands)
row Vector: x1:hot, x2:hot, x3:warm, x4:warm, x5:ok, x6:ok, x7:cool, x8:cool
brace 0-1: quick
brace 2-3: slower
brace 4-5: slow
brace 6-7: very slow
::

::bars After how many tokens has a hand gone round once? (Llama 3.1, log scale)
scale: log
Pair 1 | 6 tokens | 6.3 | hot
Pair 16 | 136 | 136
Pair 32 | 3,600 | 3619
Pair 48 | 96,000 | 96241
Pair 64 | 2.6 million | 2559195 | good
::

The quick hands know exactly what is one or two words away. The slow ones know "about 20,000 words ago". The speeds come from one number, the **base** (`rope_theta`): 10,000 in the first paper, 500,000 in Llama 3.1. A larger base makes the slow hands slower, so it suits longer texts.

## Where it sits in the model
Not at the start, but **inside the attention of every block**. Only the queries and keys are turned. The values, which carry the content, stay as they are.

::flow In every block: turn Q and K, leave V alone
Token vectors:c@0,1 | Query:s@1,0 | Key:s@1,1 | Value:s@1,2
turn by place:hl@2,0 | turn by place#2:hl@2,1 | Attention:ok@3,1
Token vectors > Query
Token vectors > Key
Token vectors > Value
Query > turn by place
Key > turn by place#2
turn by place > Attention
turn by place#2 > Attention
Value > Attention
::

It has no parameters and costs almost nothing: four multiplications and two additions per pair. One thing matters for servers: the [KV cache](kv-cache.html) holds keys that are **already turned**. So a saved piece of text can be used again only at the same place, normally the beginning.

## Stretching: from 8,000 to 128,000 tokens
A model has seen only the angles of its training. If it was trained with 8,192 tokens, the slow hands never went further. Place 100,000 gives angles that it has never met, and it writes nonsense.

The trick: do not go further, **go in smaller steps**. If you turn 4 times slower, 32,000 places use the same angles as 8,000 before.

::cells Stretching by 4: new places are squeezed into the known range
row Place in the text: 0, 4, 8, 16:hot, 32:hot
row Divided by 4: 0:ok, 1:ok, 2:ok, 4:ok, 8:ok
note: Trained only up to place 8. After dividing, place 32 uses an angle that the model knows.
::

If you squeeze **all** hands, the quick ones become less exact: "one word before" gets blurred. So better methods leave the quick hands alone and slow down only the slow ones. The best known one is **YaRN** (2023). After that a short extra training is usual.

::stack Real models that were stretched
cols: Model | First trained for | Stretched to | Method
{plain} Llama 3.1 | 8,192 | 131,072 | its own rule, slow hands only
{plain} gpt-oss (2025) | 4,096 | 131,072 | YaRN, factor 32
{plain} DeepSeek-V3 | 4,096 | 163,840 | YaRN, factor 40
::

You find these numbers in the file `config.json` of each model, under `rope_scaling`.

> warn: Allowed is not the same as good|"128K context" means that the angles work. It does not mean that the model uses every place equally well. Test with your own long texts. More in [long context](long-context.html).

## In Python
```python
import numpy as np

def rope(v, place, base=10000.0):
    d = len(v)
    angle = place * base ** (-np.arange(0, d, 2) / d)     # one speed per pair
    x, y = v[0::2], v[1::2]
    out = np.empty(d)
    out[0::2] = x * np.cos(angle) - y * np.sin(angle)     # turn each pair
    out[1::2] = x * np.sin(angle) + y * np.cos(angle)
    return out

rng = np.random.default_rng(1)
q, k = rng.normal(size=8), rng.normal(size=8)
print(round(float(rope(q, 5) @ rope(k, 2)), 4))           # distance 3
print(round(float(rope(q, 1005) @ rope(k, 1002)), 4))     # distance 3: same number
print(round(float(rope(q, 5) @ rope(k, 3)), 4))           # distance 2: another number
```

## The official words
| They say | It means |
| **Rotation** | Turning a vector without changing its length |
| **Frequency (theta)** | How quickly a pair of numbers turns from place to place |
| **Position interpolation** | A long text is pressed into the places that the model knows |
| **NTK-aware scaling** | It stretches mostly the slow turns, so near words stay exact |
| **Context extension** | Making the window longer after the training |

!! RoPE turns the query and key vectors by an angle proportional to the position, so their dot product depends only on the distance.
!! Each pair of numbers turns at its own speed, like the hands of a clock: quick ones for near words, slow ones for far words.
!! To extend the context you make the turning slower, for example with YaRN, so that new positions fall into the known range.

?? Which vectors does RoPE change?
The queries and the keys in every block. The values and the embeddings stay as they are.
?? Why does the dot product show only the distance?
Both vectors are turned by their own place. The angle between them depends only on the difference.
?? Why are there many speeds and not one?
A single hand looks the same again after one full turn. Slow hands show large distances, quick ones show small distances.
?? What does a larger base such as 500,000 do?
The slow pairs turn even more slowly, so that much longer texts still have different angles.
?? Why can a cached piece of text not simply be moved to another place?
The saved keys are already turned for their old position.
