title: Causal mask: never look into the future
sum: A model that writes from left to right must not see the words that come later. A small table with minus infinity takes care of it. This rule is also the reason why the KV cache works.
words: causal mask masked self-attention triangular minus infinity autoregressive decoder future tokens padding mask lookahead training parallel bidirectional
---
In the table of attention weights the upper right corner was empty. That was no accident. A language model learns to guess the **next** word. If it could see this word, guessing would be too easy, and it would learn nothing. The tool that hides the future is the **causal mask**.

> ex: A test with the solutions on the back|You practise for an exam. On each sheet the question is on the front, the solution on the back. If you turn the sheet too early, you will be right every time and still fail the exam. The mask makes sure that nobody turns the sheet.

## One text gives many exercises
During training the model gets a whole sentence, and it guesses at **every** place at the same time. So a text with six tokens is five exercises in one step.

::cells One sentence, five exercises at once
row Exercise 1: The:cool, ?:hot
row Exercise 2: The:cool, soup:cool, ?:hot
row Exercise 3: The:cool, soup:cool, burned:cool, ?:hot
row Exercise 4: The:cool, soup:cool, burned:cool, because:cool, ?:hot
row Exercise 5: The:cool, soup:cool, burned:cool, because:cool, Ben:cool, ?:hot
::

This is the great advantage over [older models](before-transformers.html): all exercises are calculated in one go. But all tokens lie side by side in the memory. Without a rule, exercise 2 could simply look at "burned".

## The trick: minus infinity
Before [softmax](softmax.html), every forbidden place gets the score minus infinity. And e to the power of minus infinity is exactly 0. So these tokens get a weight of 0, and the rest still adds up to 1.

::matrix The scores, the mask, and the weights after softmax
[scores]
cols: soup, burned, it
rows: soup, burned, it
1.4, 0, 0.7
0.7, 0.7, 0
3.5, 0.7, 1.4
op +
[mask]
cols: soup, burned, it
0, -∞:hot, -∞:hot
0, 0, -∞:hot
0, 0, 0
op softmax
[weights] heat max=1
cols: soup, burned, it
1.00, 0:gap, 0:gap
0.50, 0.50, 0:gap
0.85, 0.05, 0.10
note: "soup" may only look at itself. "it" is last and may look at all three.
::

Setting the weights to zero **after** softmax would not be the same. Then a row would no longer add up to 1, and the hidden tokens would still have had an influence on the shares.

## What the mask looks like for a longer text
::matrix The mask for eight tokens: each row is one token that looks back
[may look? (row looks at column)] nonum
cols: 1, 2, 3, 4, 5, 6, 7, 8
rows: 1, 2, 3, 4, 5, 6, 7, 8
1:ok, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok
note: Green = allowed. It is a triangle, so people also call it a triangular mask.
::

## The big gift for inference
Look at the first rows again. The row of token 1 does not depend on any later token. Neither does the row of token 2. So when a new word is added at the end, **nothing changes for the old ones**.

::cells A new word arrives: only one row is new
row Before: The:dim, soup:dim, burned:dim
row After: The:dim, soup:dim, burned:dim, because:hot
note: The results for the three old words stay exactly the same. You can save them.
::

This is why a program can keep the keys and values of old tokens and use them again. Without the causal mask there would be no [KV cache](kv-cache.html), and every new word would need the whole calculation again.

> tip: A good interview answer|"Why can we cache keys and values?" Because of the causal mask. An earlier token never sees a later one, so its key and value can never change.

## Other masks you will meet
::stack Who may look at whom
cols: Mask | Rule | Used for
{good} Causal | only backwards | models that write: GPT, Llama, Qwen
{tcp} None (both directions) | everybody sees everybody | models that only read: [BERT](encoder-decoder.html)
{warm} Padding | nobody looks at filler tokens | texts of different length in one batch
{app} Sliding window | only the last, for example, 4,096 tokens | saving work with [long texts](long-context.html)
{plain} Documents | not across the border between two documents | several short texts packed into one training row
::

::matrix Padding: two texts of different length share one table
[batch]
cols: 1, 2, 3, 4, 5
rows: text A, text B
Good:cool, morning:cool, dear:cool, Anna:cool, !:cool
Hello:cool, Ben:cool, pad:dim, pad:dim, pad:dim
note: The filler tokens are masked. They cost calculating time, but they must not change the result.
::

## In Python
```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

n = 3
mask = np.triu(np.full((n, n), -np.inf), k=1)     # minus infinity above the diagonal
scores = np.array([[1.41, 0.00, 0.71],
                   [0.71, 0.71, 0.00],
                   [3.54, 0.71, 1.41]])
print(softmax(scores + mask).round(2))
# [[1.   0.   0.  ]
#  [0.5  0.5  0.  ]
#  [0.85 0.05 0.1 ]]
```

## Is the mask needed while the model writes?
When it writes, the later words do not exist yet. With a KV cache each step has only one new token, and it may look at everything that is there. So no mask is needed in this phase. For the first phase, when the whole question is read at once, the mask is needed, exactly as in training.

::matrix Reading four tokens at once needs the mask. Writing one token needs only a full row
[reading the question] nonum
cols: 1, 2, 3, 4
rows: 1, 2, 3, 4
1:ok, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 0:dim
1:ok, 1:ok, 1:ok, 1:ok
op then
[writing token 5] nonum
cols: 1, 2, 3, 4, 5
rows: 5
1:ok, 1:ok, 1:ok, 1:ok, 1:hot
op then
[writing token 6] nonum
cols: 1, 2, 3, 4, 5, 6
rows: 6
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:hot
::

## The official words
| They say | It means |
| **Masked self-attention** | Attention in which the future is hidden |
| **Look-ahead mask** | Another name for the same mask |
| **Autoregressive** | Each new token is made from the ones before it |
| **Bidirectional attention** | Without this mask: every word sees both sides, as in BERT |
| **Teacher forcing** | In training the real words stand in the input, not the model's own guesses |

!! The causal mask sets the scores of later tokens to minus infinity, so their weight after softmax is zero.
!! It lets the model learn from all places of a text at the same time without cheating.
!! Because old tokens never see new ones, their keys and values never change. That makes the KV cache possible.

?? Why minus infinity and not zero?
A score of zero still gives a positive weight after softmax. Only minus infinity gives exactly zero.
?? When is the mask applied, before or after softmax?
Before. Then the allowed weights still add up to one.
?? How many exercises does a text with 1,000 tokens give in one training step?
999: at every place the model guesses the next token.
?? What is a padding mask for?
Texts in a batch have different lengths. The short ones are filled up, and the mask hides the filler tokens.
?? What would happen to the KV cache without a causal mask?
Each new token would change the results of all old tokens, so nothing could be reused.
