title: Count the parameters of a real model
sum: From five numbers in a small file you calculate the size of a model, exactly to the last digit. Interviewers love this, because it shows whether you know what is inside.
words: parameter count calculate config.json hidden size intermediate size num_attention_heads num_key_value_heads vocab size formula 8b 70b memory estimate
---
"How many parameters does this model have, and where are they?" It sounds hard. But you know all the tables by now. You only have to multiply their sides and add up. We do it for Llama 3.1 8B and check the result against the real files.

> ex: How much paint for a house?|You do not measure every spot. You take the sides of each wall, multiply, add up the walls of one floor and multiply by the number of floors. A model is a house with 32 equal floors.

## The five numbers you need
Every open model has a file `config.json`. These lines are enough:

::note From the config.json of Llama 3.1 8B
hidden_size: 4096 || **d**, the width: numbers per token
num_hidden_layers: 32 || the number of blocks
intermediate_size: 14336 || the width in the middle of the feed-forward part
num_key_value_heads: 8 || 8 heads for keys and values, against 32 for queries
vocab_size: 128256 || rows of the first and the last table
::

One more number follows from them: 4,096 / 32 heads = 128 numbers per head. So keys and values have 8 × 128 = 1,024 numbers.

## One floor
::matrix The seven tables of one block
[table] tight
cols: shape, parameters
rows: query, key, value, output, gate, up, down
4096 × 4096, 16 777 216:cool
4096 × 1024, 4 194 304:cool
4096 × 1024, 4 194 304:cool
4096 × 4096, 16 777 216:cool
4096 × 14336, 58 720 256:warm
4096 × 14336, 58 720 256:warm
14336 × 4096, 58 720 256:warm
note: Attention together 41,943,040. Feed-forward together 176,160,768.
::

Two norms with 4,096 numbers each add 8,192. One block has **218,112,000** parameters.

## The whole house
::steps Add it up
First table | 128,256 × 4,096 | 525,336,576
32 blocks | 32 × 218,112,000 | 6,979,584,000
Last norm | 4,096 | 4,096
Last table | 4,096 × 128,256 | 525,336,576
Sum | everything together | **8,030,261,248**
::

::bars Where the 8.03 billion parameters are
Feed-forward | 5.64 billion (70%) | 5.637 | hot
Attention | 1.34 billion (17%) | 1.342
First and last table | 1.05 billion (13%) | 1.051
Norms | 0.0003 billion | 0.0003
::

Does it fit reality? With 2 bytes per number it must be 16.06 GB. The four files of the model on Hugging Face have 4.98 + 5.00 + 4.92 + 1.17 GB, together 16.07. The small rest is the header and rounding. It fits.

## The quick way for the whiteboard
Nobody expects ten digits. Learn this rule for the usual kind of model:

::flow The rule of thumb
Attention:s@0,0 | Feed-forward:s@1,0 | Two tables:s@2,0
2.5 × d × d per block:p@0,1 | 10.5 × d × d per block:p@1,1 | 2 × V × d:p@2,1
Attention > 2.5 × d × d per block: q, k, v, o
Feed-forward > 10.5 × d × d per block: 3 × 3.5
Two tables > 2 × V × d
::

So one block is about **13 × d × d**, if the middle is 3.5 times as wide as the vector and the key and value tables are a quarter. For the 8B model: 13 × 4,096² × 32 = 6.98 billion, plus two tables with 1.05 billion. Together 8.03 billion.

Try it with the 70B model: d = 8,192, 80 blocks. 13 × 8,192² × 80 = 69.8 billion. Plus tables: 2.1 billion. That gives 71.9 billion. The real number is 70.55 billion, because there the key and value tables are only an eighth. Close enough for a whiteboard.

::stack The same family, three sizes
cols: Llama 3.1 | Width d | Blocks | Middle | Parameters | In 16 bit
{plain} 8B | 4,096 | 32 | 14,336 | 8.03 billion | 16 GB
{plain} 70B | 8,192 | 80 | 28,672 | 70.55 billion | 141 GB
{hot} 405B | 16,384 | 126 | 53,248 | 405.9 billion | 812 GB
::

## Let Python do it
```python
def count(d, blocks, heads, kv_heads, middle, vocab, tied=False):
    head = d // heads
    attention = d * d + 2 * d * kv_heads * head + d * d       # q, k and v, output
    feed_forward = 3 * d * middle                             # gate, up, down
    norms = 2 * d
    tables = vocab * d * (1 if tied else 2)                   # first and last table
    return blocks * (attention + feed_forward + norms) + d + tables

print(f"{count(4096, 32, 32, 8, 14336, 128256):,}")        # 8,030,261,248
print(f"{count(8192, 80, 64, 8, 28672, 128256):,}")        # 70,553,706,496
print(f"{count(16384, 126, 128, 8, 53248, 128256):,}")     # 405,853,388,800
```

## What you can do with this number
::stack One number, four answers
cols: You want to know | Calculate | For 8B
{ip} Memory for the weights | parameters × bytes | 16 GB in BF16, 4 GB in 4 bit
{tcp} Work per token | parameters × 2 FLOP | about 16 billion
{hot} Tokens per second for one user, at best | memory speed / size of the weights | 3,350 / 16 = about 210 on an H100
{app} Memory for full training | parameters × 16 bytes | 128 GB
::

The third line is the most useful one. Why it is true stands in [the memory limit](memory-bound.html).

> warn: Two traps|1. Some models have no last table of their own (tied): count the table once. 2. In a [mixture of experts](mixture-of-experts.html) the total number decides the memory, but only the active part decides the work.

## The official words
| They say | It means |
| **num_attention_heads, num_key_value_heads** | The same for the 32 heads and the 8 KV heads |
| **Weight tying** | The first and the last table are the same one, which saves weights |
| **Order of magnitude** | Roughly right: 8 billion, not 800 million |

!! Each block has about 13 times d squared parameters, and three quarters or more of them are in the feed-forward part.
!! Weights in GB are parameters in billions times bytes per parameter.
!! From the config you need five numbers: width, blocks, middle width, key-value heads, vocabulary.

?? Where are most of the parameters of a dense model?
In the feed-forward parts: about 70% of the whole Llama 3.1 8B.
?? Why are the key and value tables smaller than the query table?
Several query heads share one key and one value head, so these tables have fewer columns.
?? How many parameters has a table that turns 4,096 numbers into 14,336?
4,096 × 14,336, about 58.7 million.
?? A model has 32 billion parameters. How large is it in 4 bit?
About 16 GB.
?? What does "tied embeddings" change in the count?
The first and the last table are the same, so it is counted only once.
