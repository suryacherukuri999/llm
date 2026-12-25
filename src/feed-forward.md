title: Feed-forward network: thinking alone
sum: After attention has collected information, a small network works on each token alone. It holds about 80 percent of the parameters of every block. Much of what a model knows is stored here.
words: feed-forward network ffn mlp swiglu gated linear unit silu gelu hidden size intermediate expansion facts knowledge storage parameters
---
[Attention](attention-idea.html) lets the tokens exchange information. But exchanging is not the same as working with it. The second half of every block does that. It is a small [neural network](neurons-and-layers.html), and it handles each token **alone**. It is called the **feed-forward network** (FFN) or MLP.

> ex: The meeting and the desk|In the meeting everyone hears what the others know. Then everyone goes back to their own desk and thinks it through. The meeting is attention, the desk is the feed-forward part. A transformer block is one meeting and one time at the desk.

## Wide, then narrow again
The network makes the vector longer, bends the numbers, and makes it short again. In Llama 3.1 8B: from 4,096 to 14,336 and back.

::arch The feed-forward part of one block (Llama 3.1 8B)
Vector of one token | c | 4,096 numbers
Make it wide | s | × W_up and × W_gate: 14,336 numbers
Switch | hl | the gate decides what may pass
Make it narrow | s | × W_down: 4,096 numbers
Added to the old vector | ok | nothing is thrown away
::

::net The same part as a network: short, wide, short (only a few neurons are drawn)
layer 4,096 in: x1, x2, ..., x4096
layer 14,336 in the middle: open:ok, closed:dim, open:ok, closed:dim, ..., open:ok
layer 4,096 out: y1, y2, ..., y4096
gap: 200
::

Why wider? Each of the 14,336 places is like one small question about the token. "Is this about cooking?" "Is this a number?" "Is this the capital of a country?" More room means more questions.

## The switch: SwiGLU
Older models used one matrix up, a bend, one matrix down. Newer ones use **two** matrices up. One gives the content, the other one works as a switch: near 0 means closed, a larger number means open. Content and switch are multiplied place by place.

::matrix A small example with three places in the middle
[token]
1
2
op × W_gate, SiLU
[switch]
3.93:ok
-0.14:dim
1.76:ok
op ·
[content | token × W_up]
3
3
1
op =
[result]
11.78:ok
-0.43:dim
1.76:ok
op × W_down
[out]
5.47:hot
-2.19:hot
note: The second place is nearly closed: a 3 comes in, only −0.43 goes out.
::

The name is **SwiGLU**: Swi for the curve (Swish, also called SiLU), GLU for "gated linear unit". Llama, Qwen, DeepSeek and most others use it.

::stack Two generations
cols: | Old (GPT-2) | New (Llama, Qwen)
{plain} Matrices | 2: up, down | 3: gate, up, down
{plain} Bend | GELU | SiLU as a switch
{plain} Width in the middle | 4 × width | about 2.7 to 3.5 × width
{plain} Bias numbers | yes | mostly no
::

## Where facts live
Researchers found a helpful way to see it. Every place in the middle has two halves:

- the row of the matrix **up** asks a question: "Does the vector look like *capital* and *France*?"
- the column of the matrix **down** gives an answer: "Then add something that points to *Paris*."

::flow One of the 14,336 places as a small note: if this, then add that
Vector of the last token:c@0,0 | about France? about capitals?:p@1,0 | open the switch:hl@2,0
Vector points to Paris:ok@1,1 | add the direction of Paris:s@2,1
Vector of the last token > about France? about capitals?
about France? about capitals? > open the switch: yes
open the switch > add the direction of Paris
add the direction of Paris > Vector points to Paris
::

This is a simplified picture. In reality one fact is spread over many places, and one place helps with many facts. But it explains well why larger models know more: they have more places.

## Each token alone
The FFN has no idea of the neighbours. It does the same calculation for each token, with the same weights. So all tokens can be done at the same time, in any order.

::flow Tokens meet only in attention
The:c@0,0 | soup:c@1,0 | burned:c@2,0
Attention, all together:hl@1,1
FFN for The:s@0,2 | FFN for soup:s@1,2 | FFN for burned:s@2,2
The > Attention, all together
soup > Attention, all together
burned > Attention, all together
Attention, all together > FFN for The
Attention, all together > FFN for soup
Attention, all together > FFN for burned
::

## Most of the parameters are here
::bars Parameters in one block of Llama 3.1 8B
Feed-forward (3 matrices) | 176.2 million | 176.2 | hot
Attention (4 matrices) | 41.9 million | 41.9
Norms | 0.008 million | 0.008
::

81% of a block. Three times 14,336 × 4,096 = 58.7 million. This has two consequences that you will meet again:

1. If you want to make a model smaller, the feed-forward part is the first place to look. See [quantization](quantization.html).
2. If you want a model that knows more but does not calculate more, you give it many feed-forward networks and use only a few of them per token. That is a [mixture of experts](mixture-of-experts.html).

## In Python
```python
import numpy as np

def silu(x):
    return x / (1 + np.exp(-x))

def feed_forward(x, W_gate, W_up, W_down):
    return W_down @ (silu(W_gate @ x) * (W_up @ x))    # switch × content, then narrow

x = np.array([1.0, 2.0])
W_gate = np.array([[2, 1], [1, -2], [0, 1.0]])
W_up = np.array([[1, 1], [3, 0], [2, -0.5]])
W_down = np.array([[0.5, 1, 0], [0, 1, -1.0]])
print(feed_forward(x, W_gate, W_up, W_down).round(2))   # [ 5.47 -2.19]
```

## The official words
| They say | It means |
| **Multilayer perceptron (MLP)** | Another name for the feed-forward part |
| **Hidden size, intermediate size** | The narrow vector (4,096) and the wide one (14,336) |
| **Expansion ratio** | Wide divided by narrow, here 3.5 |
| **Position-wise** | It works on each token alone |

!! Attention moves information between tokens, the feed-forward network processes each token alone.
!! It widens the vector, lets a gate decide what passes, and narrows it again.
!! About 80% of the parameters of each block sit in its feed-forward part.

?? Can the feed-forward part see other tokens?
No. Each token is handled alone. Only attention lets tokens exchange something.
?? What does the gate in SwiGLU do?
It multiplies every place of the content by a number: near zero closes it, a larger number lets it pass.
?? Why is the middle wider than the input?
Every place can react to one pattern. More places can recognise and store more.
?? How many parameters has the FFN of one Llama 3.1 8B block?
3 × 14,336 × 4,096, about 176 million.
?? Which part becomes "experts" in a mixture-of-experts model?
The feed-forward network. There are many of them, and a router chooses a few for each token.
