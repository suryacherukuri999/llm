title: Pruning and low rank: leave something out
sum: Instead of storing every weight in fewer bits you can throw weights away, or replace a big table by two thin ones. When that works, and why quantization usually wins.
words: pruning sparsity unstructured structured magnitude wanda sparsegpt minitron 2:4 sparse lottery ticket low rank factorization svd compression remove layers heads neurons
---
Many weights of a finished model are close to zero. Do we need them at all? **Pruning** means cutting them off, like dry branches of a tree. A related idea, **low rank**, finds that a big table holds less information than its size suggests.

> ex: A thinner cookbook|You can print a cookbook in smaller letters (quantization). You can tear out recipes that nobody cooks (pruning). Or you notice that all soups are "basic soup plus three changes" and write only the changes (low rank).

## Two ways to cut
::matrix Unstructured: single small weights become 0
[before] tight
0.90, -0.10, 0.40, 0.05
-0.20, 0.70, 0.02, -0.60
0.08, -0.50, 0.30, 0.10
op →
[half of them removed] tight
0.90:ok, 0:gap, 0.40:ok, 0:gap
0:gap, 0.70:ok, 0:gap, -0.60:ok
0:gap, -0.50:ok, 0.30:ok, 0:gap
note: The table keeps its size. There are only holes in it.
::

::matrix Structured: a whole column disappears
[before] tight
0.90, -0.10, 0.40, 0.05:hot
-0.20, 0.70, 0.02, -0.60:hot
0.08, -0.50, 0.30, 0.10:hot
op →
[after] tight
0.90:ok, -0.10:ok, 0.40:ok
-0.20:ok, 0.70:ok, 0.02:ok
0.08:ok, -0.50:ok, 0.30:ok
note: The table is really smaller now. But −0.60 was important, and it is gone too.
::

::stack Holes or whole parts?
cols: | Unstructured (holes) | Structured (whole parts)
{plain} Removed | single weights | neurons, heads, whole blocks
{good} Quality | better at the same share | worse, needs training afterwards
{hot} Speed | hardly any gain on normal cards | real gain everywhere
{plain} Memory | needs a list of the holes | simply smaller
::

The word in the first row, last column is the point: a graphics card is built for full tables. It multiplies a zero as slowly as any other number. So holes alone do not make it faster. NVIDIA cards know one special pattern, **2:4**: in each group of four neighbours exactly two are zero. Then the units can skip them.

::cells The 2:4 pattern: two of four neighbours are zero, everywhere
row Weights: 0.9:ok, 0:gap, 0.4:ok, 0:gap, 0:gap, 0.7:ok, 0:gap, -0.6:ok, 0:gap, -0.5:ok, 0.3:ok, 0:gap
note: Stored are only the six values and two bits for the place of each one.
::

## Which weights can go?
- **The smallest ones** (magnitude pruning): simple, but blind. A small weight behind a huge input can be important.
- **Weight × input** (Wanda, 2023): remove where the product is small. You know the idea from [AWQ](awq-smoothquant.html).
- **SparseGPT** (2023): after a cut the remaining weights repair the error, like in [GPTQ](gptq.html). It removed half of the weights of a model with 175 billion parameters in under 4.5 hours, with a small loss.

::curve How wrong is the result when the smallest weights are cut? (random weights)
x: removed weights in percent
y: error of the result in %
xr: 0, 95
yr: 0, 80
xt: 0=0, 25=25, 50=50, 75=75, 90=90
yt: 0=0, 20=20, 40=40, 60=60, 80=80
line error [hot]: 0 0, 25 9.1, 50 26.4, 75 52.4, 90 74.7
mark 50 26.4 al: half removed: 26%
mark 25 9.1 br: a quarter removed: 9%
::

Compare: cutting **half** of the weights saves 50% and makes an error of 26%. Rounding to [4 bits](quantization.html) saves 72% and makes an error of 10%. So quantization gives more for less damage. This is the reason why it is everywhere and unstructured pruning is rare in practice.

## Where pruning is really used
Structured pruning **together with training** works very well. You take a good big model, cut it down, and train it again for a short time with the big model as [teacher](distillation.html):

::flow From 8B to 4B without starting at zero
Finished model, 8B:c@0,0 | Measure what matters least:s@1,0 | Cut neurons or blocks:hl@2,0
Small model, 4B:ok@1,1 | Short training with the 8B as teacher:w@2,1
Finished model, 8B > Measure what matters least
Measure what matters least > Cut neurons or blocks
Cut neurons or blocks > Short training with the 8B as teacher
Short training with the 8B as teacher > Small model, 4B
::

::bars Training texts needed for a small model (Minitron, 2024)
From zero | 40 | 40 | hot
Cut from a bigger model and repaired | 1 | 1 | good
::

NVIDIA calls this family Minitron: up to 40 times fewer training tokens. The small Llama 3.2 models with 1B and 3B were also cut out of Llama 3.1 8B in this way.

## Low rank: one big table from two thin ones
A table with 4,096 rows and 4,096 columns has 16.8 million numbers. If its rows are similar to each other, you can write it as a product of two thin tables:

::matrix 16.8 million numbers become 4.2 million
[W, 4096 × 4096]
:cool, :cool, :cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool, :cool, :cool
op ≈
[A, 4096 × 512]
:ok
:ok
:ok
:ok
:ok
:ok
op ×
[B, 512 × 4096]
:ok, :ok, :ok, :ok, :ok, :ok
note: 2 × 4,096 × 512 = 4,194,304 numbers: a quarter.
::

The number in the middle (512) is the **rank**. A mathematical method called SVD finds the best A and B for a given rank.

```python
import numpy as np

rng = np.random.default_rng(4)
core = rng.normal(size=(512, 64)) @ rng.normal(size=(64, 512)) / 8    # rank 64
W = core + 0.35 * rng.normal(size=(512, 512))                         # plus noise
U, S, V = np.linalg.svd(W)
for rank in (32, 64, 128):
    small = U[:, :rank] * S[:rank] @ V[:rank]
    error = np.linalg.norm(W - small) / np.linalg.norm(W)
    print(rank, f"{2 * 512 * rank / W.size:.0%} of the numbers, error {error:.0%}")
# 32 12% of the numbers, error 60%
# 64 25% of the numbers, error 29%
# 128 50% of the numbers, error 22%
```

Finished weight tables of LLMs are usually **not** so simple, and the error becomes too big. But the idea is alive in many places: in [LoRA](lora.html), where only the **change** of a table has a low rank, and in [MLA](mqa-gqa-mla.html), where keys and values are squeezed through a thin middle.

> tip: Say it like this in an interview|"Unstructured sparsity rarely speeds up a GPU, because dense kernels multiply zeros too. Structured pruning gives real gains but needs distillation to recover quality. For the same damage quantization saves more, so I start there, and use pruning only when I need a smaller architecture."

## The official words
| They say | It means |
| **Low-rank factorization** | One large table becomes two thin ones |
| **Lottery ticket hypothesis** | In a big network hides a small one that can learn just as well |

!! Unstructured pruning makes holes, structured pruning removes whole neurons, heads or blocks. Only the second one is faster on every card.
!! For the same damage quantization saves more memory than pruning.
!! Low rank replaces a big table by two thin ones. It lives on in LoRA and MLA.

?? Why does a table with 50% zeros not run faster on a normal card?
The card calculates full tables, zeros included. Only special patterns like 2:4 can be skipped.
?? What is better than looking only at the size of a weight?
Weight × typical input: a small weight behind a big input can matter.
?? How do you get a good 4B model from an 8B model?
Cut the least important parts and train a short time with the 8B model as teacher.
?? A 1,000 × 1,000 table with rank 100: how many numbers?
2 × 1,000 × 100 = 200,000 instead of 1,000,000.
?? Where is low rank used in modern LLMs?
In LoRA for cheap fine-tuning, and in MLA for a smaller KV cache.
