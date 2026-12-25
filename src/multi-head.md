title: Multi-head attention: several questions at the same time
sum: One round of attention can follow only one kind of question. So the model asks 32 or 64 questions side by side, each with a small part of the numbers. This costs almost nothing extra.
words: multi-head attention heads parallel split dimension head dim concat output projection induction head pattern subspace num_heads 32 heads 128
---
When you read "The soup burned because Ben forgot it", you want to know several things about "forgot": Who forgot? What? When? One table of [attention](attention-idea.html) weights gives one mixture. So a transformer does attention many times in parallel, each time with its own query, key and value matrices. Each of these is a **head**.

> ex: A group reads a contract|One person checks the money, one the dates, one the names. All read the same page at the same time. At the end they put their notes together. That is quicker and better than one person who tries to look at everything at once.

## Two heads, two questions
::arcs Head A asks: who did it?
words: The, soup, burned, because, Ben, forgot
from 5: 0 0.02, 1 0.08, 2 0.05, 3 0.05, 4 0.72 hot, 5 0.08
label: head A finds the person
::

::arcs Head B asks: what is it about?
words: The, soup, burned, because, Ben, forgot
from 5: 0 0.05, 1 0.66 hot, 2 0.17, 3 0.02, 4 0.04, 5 0.06
label: head B finds the thing
::

Nobody gives the heads their jobs. Each one starts with random numbers and finds something that is useful.

## How the numbers are divided
You might fear that 32 heads cost 32 times as much. They do not, because each head works with a **shorter** vector. Llama 3.1 8B has 4,096 numbers per token and 32 heads. So each head gets queries, keys and values with 4,096 / 32 = 128 numbers.

::flow One vector goes through many small heads and comes back together
4096 numbers:c@0,1 | Head 1:hl@1,0 | Head 2:hl@1,1 | Head 32:hl@1,2
Side by side:s@2,1 | × W_O:s@3,1
4096 numbers > Head 1: 128
4096 numbers > Head 2: 128
4096 numbers > Head 32: 128
Head 1 > Side by side
Head 2 > Side by side
Head 32 > Side by side
Side by side > × W_O: 4096
::

::steps What happens in one attention part
Make Q, K and V | Three big multiplications for all heads together | 4,096 numbers each
Cut into heads | The long lists are simply read as 32 short ones | 32 × 128
Attention in every head | Own scores, own softmax, own mixture | [the formula](query-key-value.html), 32 times
Put side by side | 32 × 128 numbers are one list again | 4,096
Mix | One more matrix, W_O, lets the heads exchange results | 4,096
::

::cells The cut is only another way to read the same list
row One query: 128 numbers:hot, 128:warm, 128:ok, 128:cool, ...:dim, 128:new
row Belongs to: head 1:hot, head 2:warm, head 3:ok, head 4:cool, ...:dim, head 32:new
note: 32 × 128 = 4,096. Nothing is copied, no number is lost.
::

## What heads really do
Researchers have looked into trained models. Some heads have a job that you can name:

::stack Heads that were found in real models
cols: Kind of head | What it looks at
{tcp} Previous token | always the word right before it
{ip} Same word | earlier places with the same word
{hot} **Induction head** | "Last time this word came, what followed it?" It copies patterns
{app} Grammar | the verb looks for its subject
{plain} First token | a parking place, when the head has nothing to say
::

The induction head is worth knowing. It is one reason why a model can learn from examples in the prompt.

::arcs An induction head: after the second "Dev" it looks at what came after the first
words: Dev, Patel, called, ., Later, Dev
from 5: 0 0.10, 1 0.78 hot, 2 0.05, 3 0.02, 4 0.02, 5 0.03
label: so the next word is probably "Patel"
::

Many other heads do a mixture of things that has no name. And some can be removed without any harm.

## How many heads?
::stack Heads in real models
cols: Model | Width | Query heads | Numbers per head
{plain} GPT-2 small | 768 | 12 | 64
{plain} Llama 3.1 8B | 4,096 | 32 | 128
{plain} Llama 3.1 70B | 8,192 | 64 | 128
{plain} Qwen3-32B | 5,120 | 64 | 128
::

You see 128 again and again. Larger models get more heads, not longer ones. In Qwen3-32B 64 × 128 is 8,192, more than the width of 5,120. That is allowed: the matrices translate between the two lengths.

> note: Fewer heads for keys and values|In newer models several query heads share one key head and one value head. Llama 3.1 8B has 32 query heads but only 8 for keys and values. That makes the KV cache four times smaller. It is called [grouped-query attention](mqa-gqa-mla.html) and is a favourite question in inference interviews.

## In Python
```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def multi_head(x, Wq, Wk, Wv, Wo, heads):
    n, d = x.shape                                       # n tokens, d numbers each
    cut = lambda m: m.reshape(n, heads, d // heads).transpose(1, 0, 2)
    q, k, v = cut(x @ Wq), cut(x @ Wk), cut(x @ Wv)      # (heads, n, d per head)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(d // heads)
    scores += np.triu(np.full((n, n), -np.inf), k=1)     # causal mask
    out = softmax(scores) @ v                            # each head mixes for itself
    return out.transpose(1, 0, 2).reshape(n, d) @ Wo     # side by side, then mix

rng = np.random.default_rng(0)
W = [rng.normal(size=(64, 64)) / 8 for _ in range(4)]
print(multi_head(rng.normal(size=(5, 64)), *W, heads=8).shape)   # (5, 64)
```
The shape at the end is the same as at the beginning. That is why you can put as many blocks in a row as you like.

## The official words
| They say | It means |
| **Head dimension** | The numbers per head: 4,096 ÷ 32 = 128 |
| **Concatenate (concat)** | Put the results of all heads side by side |
| **Output projection (W_O)** | The last table. It mixes the results of the heads |
| **Subspace** | The smaller space in which one head works |
| **num_attention_heads** | The number of heads in the config file |

!! Multi-head attention runs several small attentions in parallel, each with its own learned question.
!! The width is divided among the heads, so 32 heads cost about as much as one large one.
!! The results are put side by side and mixed by the output matrix W_O.

?? Why not one single large head?
One head gives only one set of weights per token. Several heads can follow several relations at the same time.
?? A model has a width of 4,096 and 32 heads. How long is the query of one head?
4,096 / 32 = 128 numbers.
?? What is the matrix W_O for?
It mixes the results of all heads, which stand side by side, into one vector again.
?? What does an induction head do?
It finds an earlier place with the same word and looks at what followed there, so patterns can be continued.
?? Who decides what each head looks for?
Nobody. It is found in training, and many heads have no clear name.
