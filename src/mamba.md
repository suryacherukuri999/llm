title: Mamba and hybrids: one sheet of notes instead of a full shelf
sum: The KV cache grows with every token. Newer blocks keep a memory of fixed size instead and change it word by word. How that works, why it forgets, why large models of 2026 mix both kinds, and what it means for the server.
words: mamba ssm state space model linear attention gated deltanet hybrid model jamba qwen3.5 qwen3-next nemotron 3 kimi linear selective state recurrent rnn o(n) constant memory delta rule snapshot prefix cache hybrid kv cache
---
A transformer writes a [note about every token](kv-cache.html) and never throws one away. That is exact, but the shelf with the notes grows and grows. With 100,000 tokens Llama 3.1 8B needs 13 GB for **one** user, nearly as much as for the whole model. Can a model live with a memory that does **not** grow?

> ex: Two ways to listen to a long talk|Anna records everything. She can look up each word later, but her shelf fills up. Ben has one single sheet of paper. He writes, erases and corrects while he listens. At the end he has only one sheet, with the important things. A detail from the beginning may be lost.

::curve Memory for one user (from the sizes in the model files)
x: tokens so far, in thousands
y: GB
xr: 0, 100
yr: 0, 14
xt: 0=0, 25=25, 50=50, 75=75, 100=100
yt: 0=0, 4=4, 8=8, 12=12
line Llama 3.1 8B [hot]: 0 0, 100 13.1
line Qwen3.5 9B [warm]: 0 0.05, 100 3.33
line Nemotron 3 Nano [good]: 0 0.05, 100 0.66
::

## The sheet
A block of this kind has a table of numbers, the **state**. With each token three things happen:

::flow What one token does with the sheet
Old sheet:cache@0,0 | Erase a little:w@1,0 | Add the new:w@2,0
Token:c@0,1 | Read from the sheet:hl@1,1 | New sheet:cache@2,1
Output:ok@1,2
Old sheet > Erase a little
Erase a little > Add the new
Add the new > New sheet
Token > Read from the sheet
New sheet > Read from the sheet
Read from the sheet > Output
::

This sounds like the [old RNN](before-transformers.html). Three things are different. The sheet is **much larger**: half a million numbers per block instead of a thousand. Learned **gates** decide for each token what is erased and what is written ("um" changes nothing, a name changes a lot). And the update is only adding and multiplying, so in the training a whole text can be calculated **in parallel**. **Mamba** (December 2023) was the first model of this kind that could compete with transformers.

## From attention to a sheet
It is nice to see that the sheet is not a strange new idea. Take [attention](query-key-value.html) and leave out only one thing, the [softmax](softmax.html). Then every past token gives "its value × how well its key fits to the question". This sum can be calculated in another order. For each token you multiply value and key first, and add the results into **one table**:

::matrix Two tokens written into one sheet
[token 1 | value (3 5), key (1 0)]
3, 0
5, 0
op +
[token 2 | value (2 7), key (0 1)]
0, 2
0, 7
op =
[sheet | asked with (0 1) it gives (2 7)]
3, 2:ok
5, 7:ok
::

```python
import numpy as np

rng = np.random.default_rng(0)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
d = 64
k, v, q = unit(rng.normal(size=(500, d))), rng.normal(size=(500, d)), rng.normal(size=d)

way1 = sum(v[i] * (k[i] @ q) for i in range(500))     # look back at all 500 notes
S = np.zeros((d, d))                                  # one sheet of fixed size
for i in range(500):
    S += np.outer(v[i], k[i])                         # each token changes the same sheet
print(np.allclose(way1, S @ q), S.size, k.size + v.size)      # True 4096 64000
```

The same result, with 4,096 numbers instead of 64,000. This family is called **linear attention**.

## The price: a sheet can be full
Here the sheet has 64 × 64 numbers. We write facts on it ("key belongs to value") and ask for each one afterwards:

::curve How many facts can be read back? (measured with a 64 × 64 sheet)
x: facts written on the sheet
y: right answers, in %
xlog
xr: 16, 1024
yr: 0, 108
xt: 16=16, 64=64, 256=256, 1024=1024
yt: 0=0, 50=50, 100=100
line sheet [hot]: 16 100, 32 100, 64 100, 128 99, 256 73, 512 31, 1024 10
line one note per token [good]: 16 100, 1024 100
::

Up to a certain number everything is fine, then the facts cover each other. So such blocks are good at "what is this about?", and weaker at "what was the number on page 3?".

**Better erasing.** First you hear "Anna lives in Rome", later "Anna lives in Oslo". If you only add, both stand on the sheet with equal strength. The **delta rule** first looks up what the sheet says for "Anna", and writes only the difference:

::matrix Ask the sheet: where does Anna live? (measured, 1 = clearly yes)
[ ]
cols: Rome, Oslo
rows: only adding, delta rule
0.88:hot, 0.88:hot
−0.12:ok, 1.00:ok
::

With a gate that can also forget, this is the **Gated DeltaNet** (December 2024), which is used in the Qwen models.

## Hybrids: most blocks with a sheet, some with a shelf
The best models of this kind take both. Many cheap blocks carry the general meaning, and a few normal attention blocks look up exact details:

::arch Qwen3.5 9B: this group of four, eight times
Token | c |
Block 1, with a sheet | s | fixed memory
Block 2, with a sheet | s | fixed memory
Block 3, with a sheet | s | fixed memory
Block 4, full attention | hl | normal KV cache, exact details
Next word | ok |
frame 2-5: × 8
::

::stack Known hybrids (for comparison: Llama 3.1 8B keeps 131 KB per token)
cols: Model | Blocks | Cache per token
{plain} Jamba, 2024 | 28 Mamba, 4 attention | 16 KB
{plain} Qwen3.5 9B, 2026 | 24 with a sheet, 8 with attention | 33 KB
{plain} Nemotron 3 Nano, 2025 | 23 Mamba, 6 attention, 23 only experts | 6 KB
::

The sheets of one user need about 50 MB in both models. That is as much as 384 tokens in the cache of Llama. From there on you save.

## What it means for the server
**Good:** more users fit on a card, long texts are cheaper to read, and writing stays quick. With 100,000 tokens in the context one step fetches 29 GB with Llama 3.1 8B, but only 19 GB with a hybrid of the same size.

**Difficult:** a sheet cannot go back. In a KV cache you simply cut off the end. From a sheet you cannot remove the last 1,000 words, just as you cannot un-bake a cake. This hurts two tricks that you know:

::lanes A new request shares 9,000 tokens with an old one
x: 0, 2k, 4k, 6k, 8k, 10k, 12k
lane KV cache :: 0-4.5 found:ok; 4.5-6 read:warm
lane Sheet :: 0-4 copy from 8k:ok; 4-6 read:warm
mark 2: photo
mark 4: photo
::

::stack Two tricks that need help
cols: Trick | Solution
{warm} [Prefix cache](prefix-caching.html) | take a "photo" of the sheet at some places, and start again from the last fitting one
{warm} [Speculative decoding](speculative-decoding.html) | keep a copy before the guesses. Wrong guess: go back to the copy
::

vLLM and SGLang can do both. They have two pools of memory, one for the shelves and one for the sheets, and you must choose how large each one is.

> note: Do not call it "the end of the transformer"|In 2026 many of the strongest models still use only attention, others mix. The Mamba-3 paper (March 2026) goes on in the same direction. In an interview say calmly: "it depends on the length of the context and on how exact the details must be".

> tip: Say it like this in an interview|"State space models and linear attention replace the growing KV cache by a fixed-size recurrent state, so memory per user is constant and prefill is linear in length. The cost is limited recall of exact details. So production models are hybrids, for example three gated DeltaNet layers and one attention layer. On the serving side the state cannot be rolled back, so prefix caching and speculative decoding need snapshots."

## The official words
| They say | It means |
| **State space model (SSM)** | The family name of models with such a sheet |
| **Linear time, O(n)** | Twice the text, only twice the work |
| **Selective** | What is kept depends on the word that comes |

!! The KV cache keeps everything and grows. A state has a fixed size and forgets.
!! Hybrids take many blocks with a state and a few with attention for exact details.
!! A state cannot be cut back. The server needs snapshots for prefix caching and speculation.

?? What must be left out of attention so that a sheet is enough?
The softmax. Then values times keys can be added up in one table before the question is known.
?? Why does a sheet forget?
It has a fixed size. With too many facts the entries cover each other.
?? What does the delta rule do better than simple adding?
It looks up the old value of this key first and writes only the difference. So old facts are replaced and not mixed.
?? Why do hybrids keep some normal attention blocks?
For exact details from far back, such as a number or a name.
?? A new request shares 9,000 tokens with an old one. Why are only 8,192 of them reused in a hybrid?
The state exists only at the places where a snapshot was taken, here at 8,192. The rest must be read again.
