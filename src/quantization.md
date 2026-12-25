title: Quantization: the same model in fewer bits
sum: Round every weight to a few steps, and the model needs a quarter of the memory and writes more than twice as fast. Why this works so well, step by step with real numbers.
words: quantization int8 int4 4-bit 8-bit scale rounding compression smaller model memory bandwidth weights precision error symmetric calibration vram speed
---
A model with 8 billion weights in [BF16](number-formats.html) needs 16 GB. Nobody needs 16 bits to say "this weight is a bit negative". **Quantization** stores the weights in 8 or 4 bits: a quarter of the memory, more than twice the speed on the same card, and answers that are nearly as good. It is the first thing that everybody does before a model goes to the users.

> ex: Prices without cents|A shop writes 3.99, 7.49 and 12.95 on the labels. For the question "which one is cheaper?" the labels 4, 7 and 13 are just as good, and they are much quicker to read. A little is lost, but the decision is the same.

## How it works: a ruler with few marks
Four bits can hold 16 different values. We use the whole numbers from −7 to 7. Now we need a **scale**: how much is one step worth? We take the largest weight of the group and give it the last mark.

largest weight 0.91 / 7 steps = **scale 0.13**

Then every weight jumps to the nearest mark:

::snap Eight weights jump to the marks of a ruler with 4 bits
range: -1, 1
levels: -0.91=-7, -0.78, -0.65, -0.52=-4, -0.39, -0.26, -0.13=-1, 0=0, 0.13=1, 0.26, 0.39=3, 0.52, 0.65=5, 0.78, 0.91=7
x: 0.42:hot, -0.13:hot, 0.91:hot, -0.58:hot, 0.07:hot, 0.25:hot, -0.36:hot, 0.64:hot
top: real weights
low: marks
::

::matrix From weights to small numbers and back
[weights]
0.42, -0.13
0.91, -0.58
0.07, 0.25
-0.36, 0.64
op / 0.13
[stored, 4 bits each]
3:ok, -1:ok
7:ok, -4:ok
1:ok, 2:ok
-3:ok, 5:ok
op × 0.13
[used again]
0.39, -0.13
0.91, -0.52
0.13, 0.26
-0.39, 0.65
note: Stored are only eight small numbers and one scale. The largest error here is 0.06: half a step.
::

::note The whole method in three lines
scale = largest value / 7 || one for each group of weights
stored = round(weight / scale) || a whole number from −7 to 7
weight ≈ stored × scale || calculated again when it is needed
::

## Why do small errors not destroy the model?
Every weight is wrong by a little: some too high, some too low. The model never uses one weight alone. It adds up thousands of products, and in a long sum many of the small errors cancel each other. The result is only a little noisy, and the [most likely token](next-token.html) usually stays the same.

::curve How wrong is the result of a layer? (random weights, simple rounding)
x: bits per weight
y: error of the result in %
xr: 2, 8
yr: 0, 70
xt: 2=2, 3=3, 4=4, 5=5, 6=6, 8=8
yt: 0=0, 20=20, 40=40, 60=60
line error [hot]: 2 67.2, 3 21.3, 4 9.9, 5 4.5, 6 2.1, 8 0.6
mark 8 0.6 a: 0.6%
mark 4 9.9 ar: 4 bits: 9.9%
mark 2 67.2 r: 2 bits: 67%
::

Look at the shape. From 8 to 4 bits the error stays moderate. Below 4 bits it explodes. That is why **4 bits** is the popular place to stop. And with clever methods such as [GPTQ and AWQ](gptq.html) the error at 4 bits becomes much smaller than here.

## One scale for how many weights?
If one weight in the group is very large, the ruler becomes very long and all small weights fall on 0. So we cut the weights into **small groups**, each with its own scale.

::cells One outlier ruins its whole group, so groups must be small
row Weights: 0.42, -0.13, 0.91, -0.58, 0.07, 0.25, -0.36, 9.0:hot
row One scale for all 8: 0:hot, 0:hot, 1, 0:hot, 0:hot, 0:hot, 0:hot, 7
row Two groups of 4: 3:ok, -1:ok, 7:ok, -4:ok, 0:hot, 0:hot, 0:hot, 7
note: With one scale six of eight weights are lost. With two groups the damage stays in one group.
::

Usual groups have 32 to 128 weights. Each group needs its own scale, so 4 bits become about 4.5 bits per weight in the file. Nobody gets anything for free.

## What you win
::bars Llama 3.1 8B: size of the file in GB
BF16, 16 bits | 16.1 | 16.1 | hot
8 bits | 8.5 | 8.5 | warm
4 bits (with scales) | 4.9 | 4.9 | good
::

**More speed.** You know that [writing is limited by memory speed](memory-bound.html): all weights must be fetched for every token. A quarter of the bytes should be up to four times faster. The makers of llama.cpp measured this with Llama 3.1 8B on one machine:

::bars Written tokens per second, measured by the llama.cpp project
16 bits | 29 | 29.2 | hot
8 bits | 51 | 50.9 | warm
4 bits (Q4_K_M) | 72 | 71.9 | good
::

2.5 times faster with 4 bits. Not 4 times, because the weights must be turned back into normal numbers, and the [KV cache](kv-cache.html) does not become smaller. **Reading** the question hardly becomes faster: that is limited by calculating.

**More users.** What the weights do not need goes to the [cache](gpu-memory.html).

::flow During the calculation: small in the memory, normal in the units
4 bit weights in memory:db@0,0 | × scale:s@1,0 | multiply in 16 bits:hl@2,0 | result:ok@3,0
16 bit vector:c@2,1
4 bit weights in memory > × scale: few bytes
× scale > multiply in 16 bits
16 bit vector > multiply in 16 bits
multiply in 16 bits > result
::

## In Python
```python
import numpy as np

def pack(w, bits=4):
    top = 2 ** (bits - 1) - 1                  # 7 for 4 bits, 127 for 8 bits
    scale = np.abs(w).max() / top
    return np.round(w / scale).astype(np.int8), scale

w = np.array([0.42, -0.13, 0.91, -0.58, 0.07, 0.25, -0.36, 0.64])
for bits in (8, 4, 2):
    q, scale = pack(w, bits)
    print(bits, q, "largest error", round(np.abs(q * scale - w).max(), 3))
# 8 [ 59 -18 127 -81  10  35 -50  89] largest error 0.003
# 4 [ 3 -1  7 -4  1  2 -3  5] largest error 0.06
# 2 [ 0  0  1 -1  0  0  0  1] largest error 0.42
```

## What you lose
::stack What to expect from a good method (rule of thumb)
cols: Format | Quality | Typical use
{good} 8 bits (FP8, INT8) | practically the same | servers with many users
{good} 4 bits, good method | a little worse, hardly visible in chats | few users, small cards, laptops
{warm} 3 bits | clearly worse | only if nothing else fits
{hot} 2 bits | often broken | research
::

Big models suffer less than small ones, because they have more weights that can balance errors. Hard tasks suffer first: long calculations, code, rare languages. So **test with your own tasks**, not with a chat about the weather.

> warn: Smaller is not always the right goal|A 70B model in 4 bits (about 40 GB) is usually much better than an 8B model in 16 bits (16 GB). But compare a 4 bit model also with a **smaller model in full quality** that needs the same memory.

## The official words
| They say | It means |
| **Symmetric quantization** | The scale has its zero exactly in the middle |
| **Zero point** | The small number that stands for 0, if the scale is shifted |
| **Calibration** | Looking at example texts to choose good scales |
| **Dequantize** | Turn the small number back into an approximate large one |
| **INT8, INT4** | Whole numbers with 8 or with 4 bits |
| **Precision** | How many bits a value has |

!! Quantization stores each weight as a small whole number and one scale for the group.
!! 4 bits need about 30% of the memory of BF16, and writing gets more than twice as fast because fewer bytes must be fetched.
!! 8 bits are practically without loss, 4 bits lose a little, below 4 bits the errors explode.

?? What two things are stored for a group of weights?
The small whole numbers, and one scale that turns them back.
?? A group has the largest weight 1.4. What is the scale for 4 bits (−7 to 7)?
1.4 / 7 = 0.2.
?? Why does quantization make writing faster, but reading hardly?
Writing is limited by fetching the weights, and there are fewer bytes now. Reading is limited by calculating.
?? Why are weights quantized in small groups?
One very large weight would make the steps of the whole group too coarse.
?? Why does a 4 bit file need more than 4 bits per weight?
The scales of the groups must be stored too.
