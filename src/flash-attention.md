title: FlashAttention: the same result without the giant table
sum: Attention compares every token with every other one. For long texts this table would be bigger than the whole memory. FlashAttention never writes it down. A trick with small tiles, explained with numbers.
words: flashattention flash attention tri dao tiling sram hbm online softmax io-aware exact attention quadratic memory flashattention-2 flashattention-3 flashattention-4 sdpa scaled dot product attention
---
For [attention](query-key-value.html) you calculate a table of scores: each token against each token. With 1,000 tokens the table has 1 million numbers. With 32,768 tokens it has 1 billion, and that for **every head**. FlashAttention (2022) gives exactly the same result, but it never stores this table. Today every training and every inference engine uses it.

> ex: Counting the money of a whole street|You want to know the average money in 1,000 houses. You could carry all wallets to one big square and count there. Or you walk from house to house with a small notebook, and write down only two numbers: the sum so far and the number of people so far. In the end the result is the same, and you never needed the square.

## How big would the table be?
::bars The table of scores for one block with 32 heads (2 bytes per number)
1,000 tokens | 0.06 GB | 0.064 | good
8,192 tokens | 4.3 GB | 4.3 | warm
32,768 tokens | 69 GB | 68.7 | hot
::

At 32,768 tokens the table of **one** block is nearly as big as an 80 GB card. At 131,072 tokens it would be 1,100 GB. But the input (q, k, v) and the output are small: they grow only in a straight line with the text. The giant thing exists only in the middle.

::curve Memory for attention in one block: with and without the table
x: tokens
y: GB
xr: 0, 32768
yr: 0, 75
xt: 0=0, 8192=8192, 16384=16 384, 32768=32 768
yt: 0=0, 25=25, 50=50, 75=75
line with the table [hot]: 0 0, 8192 4.3, 16384 17.2, 24576 38.7, 32768 68.7
line FlashAttention [good]: 0 0, 32768 0.7
mark 32768 68.7 al: 69 GB
::

## And it is not only the memory
A graphics card has two kinds of storage: a large, slower one (HBM, 80 GB) and tiny, very fast ones on the chip.

::flow The normal way writes the big table out and reads it in again, several times
q, k, v in HBM:db@0,0 | units:hl@1,0 | table of scores in HBM:db@2,0
units again:hl@1,1 | table after softmax in HBM:db@2,1
result:ok@0,1
q, k, v in HBM > units
units > table of scores in HBM: write
table of scores in HBM > units again: read
units again > table after softmax in HBM: write
units again > result
::

So normal attention is [limited by memory](memory-bound.html), although it calculates so much. The idea of FlashAttention: cut the table into **tiles** that fit into the fast storage, finish one tile completely, and keep only small notes.

::matrix The table is calculated tile by tile (red = now, green = done, white = later)
[step 1] tight
:hot, :hot, , , , 
:hot, :hot, , , , 
, , , , , 
, , , , , 
op ,
[step 2] tight
:ok, :ok, :hot, :hot, , 
:ok, :ok, :hot, :hot, , 
, , , , , 
, , , , , 
op ,
[step 3] tight
:ok, :ok, :ok, :ok, :hot, :hot
:ok, :ok, :ok, :ok, :hot, :hot
, , , , , 
, , , , , 
note: After a tile is finished, it is forgotten. Only the running sums of its rows stay.
::

## The hard part: softmax needs the whole row
[Softmax](softmax.html) divides by the sum of the **whole** row, and for safety it first subtracts the largest score of the row. But we see only a piece of the row. The solution is to correct the old notes later. An example with one query and four keys, seen in two halves:

::note Scores 2, 1 and then 3, 0. Values 10, 20 and then 30, 40
first half: largest = 2 || so e⁰ = 1 and e⁻¹ = 0.37
sum = 1.37 || 1 + 0.37
mix = 17.4 || 1 × 10 + 0.37 × 20
second half: largest is now 3 || the old notes were made with 2, so correct them: × e⁻¹ = 0.37
sum = 0.50 + 1 + 0.05 = 1.55 || old part, then the new ones
mix = 6.4 + 30 + 2.0 = 38.4 || the same with the values
result = 38.4 / 1.55 = 24.7 || the normal softmax over all four gives 24.7 too
::

Three small notes per row are enough: the largest score so far, the sum so far, the mix so far. It is **exact**, not an approximation. That is the reason for its success: nobody has to test the quality again.

```python
import numpy as np

def tiles(Q, K, V, t=256):
    n, d = Q.shape
    best, total = np.full((n, 1), -np.inf), np.zeros((n, 1))      # the small notes
    mix = np.zeros_like(V)
    for i in range(0, n, t):                                      # tile by tile
        for j in range(0, n, t):
            S = Q[i:i+t] @ K[j:j+t].T / np.sqrt(d)                # a small piece of the table
            new = np.maximum(best[i:i+t], S.max(1, keepdims=True))
            fix = np.exp(best[i:i+t] - new)                       # correct the old notes
            e = np.exp(S - new)
            mix[i:i+t] = mix[i:i+t] * fix + e @ V[j:j+t]
            total[i:i+t] = total[i:i+t] * fix + e.sum(1, keepdims=True)
            best[i:i+t] = new
    return mix / total

rng = np.random.default_rng(1)
Q, K, V = (rng.normal(size=(2048, 64)) for _ in range(3))
S = Q @ K.T / np.sqrt(64)                                         # the whole table
e = np.exp(S - S.max(1, keepdims=True))
print(np.allclose(tiles(Q, K, V), e / e.sum(1, keepdims=True) @ V))   # True
print(S.size, 256 * 256)                                          # 4194304 65536
```

The largest table in memory is 64 times smaller here, and the result is the same.

## Four generations
::stack FlashAttention grows with the cards
cols: Version | Year | What is new
{plain} 1 | 2022 | tiles and small notes. GPT-2 trained up to 3 times faster
{tcp} 2 | 2023 | better division of the work on the chip: about 2 times faster again
{good} 3 | 2024 | for the H100: calculate and fetch at the same time, FP8. 75% of the top speed
{hot} 4 | 2026 | for Blackwell cards: softmax was too slow for the new units, so it was rewritten
::

::bars Speed reached with 16 bit numbers (trillion operations per second)
Version 2 on an H100 (35%) | 350 | 350 | warm
Version 3 on an H100 (75%) | 740 | 740
Version 4 on a B200 (71%) | 1,613 | 1613 | good
::

## What it means for inference
- **Reading** long questions becomes possible and fast. Without it a prompt with 100,000 tokens would not fit into any card.
- **Writing** wins little. There the table has only one row per user, and the limit is reading the [KV cache](kv-cache.html).
- The number of calculations is **still quadratic**. Twice the text means four times the attention work. FlashAttention removes the giant memory, not the work. To save work you need [other kinds of attention](long-context.html).

You do not call it yourself. In PyTorch it hides behind `scaled_dot_product_attention`, and vLLM and SGLang choose the right version for your card.

> tip: Say it like this in an interview|"FlashAttention is exact attention that is aware of the memory hierarchy. It computes the score matrix in tiles that fit into on-chip SRAM and keeps a running max and sum for softmax, so the n × n matrix is never written to HBM. Memory goes from quadratic to linear. The FLOPs stay quadratic."

## The official words
| They say | It means |
| **IO-aware** | Built so that it makes few trips to the memory |
| **Online softmax** | Softmax that corrects itself while new scores arrive |
| **Scaled dot-product attention (SDPA)** | The PyTorch function that uses FlashAttention by itself |

!! FlashAttention calculates the table of scores in small tiles and never stores it. The result is exact.
!! Three running notes per row make softmax possible in pieces: largest score, sum, and mix.
!! Memory becomes linear, but the number of calculations stays quadratic.

?? Is FlashAttention an approximation?
No. It gives the same result as normal attention, apart from normal rounding.
?? What is kept after a tile is finished?
For each row the largest score, the sum of the weights and the mix of the values so far.
?? Why must old notes be corrected?
A later tile may have a larger score. The old numbers were made relative to the old largest one.
?? Does it make 200,000 tokens cheap?
It makes them possible, because the table needs no memory. The calculation still grows with the square.
?? Which phase of inference wins most?
Prefill, because there many tokens are compared with many tokens.
