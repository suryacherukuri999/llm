title: FP8, NVFP4, MXFP4 and 1.58 bits
sum: The number formats of modern cards. How four bits can say "0.5" and "6", why sixteen neighbours share one scale, and which card understands which format.
words: fp8 e4m3 e5m2 fp4 nvfp4 mxfp4 microscaling ocp block floating point blackwell rubin hopper low precision 1.58 bit bitnet ternary weights hardware support nf4 int4
---
[Quantization](quantization.html) stores weights in few bits. But a card must also be able to **calculate** with them. Each new generation of cards learned a smaller format: 16 bits, then 8, then 4. This page explains the names that you see on model cards since 2024.

> ex: Clothes sizes|A shop does not measure every shirt in millimetres. It has S, M, L and XL. The steps between small sizes are small, between big sizes big. That is a floating point format with 2 bits. And "children" or "adults" on the shelf is the scale: the same letter M means something else there.

## A short look back
A [floating point number](number-formats.html) has a sign, an **exponent** (how big, roughly) and a **mantissa** (the digits). Fewer bits mean less range or fewer digits:

::fp Smaller and smaller
BF16 | 1 8 7 | wide range, few digits
FP8, E4M3 | 1 4 3 | largest value 448
FP8, E5M2 | 1 5 2 | largest value 57,344, very few digits
FP4, E2M1 | 1 2 1 | only 8 different sizes
::

E4M3 means: 4 bits for the exponent, 3 for the mantissa. For weights and activations it is the usual FP8. E5M2 is used for the gradients in training, because they need a wide range.

## What can four bits say?
Without the sign only eight values remain: 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Near zero the steps are small, far away they are big. We take our eight weights again and choose the scale so that the largest one (0.91) becomes 6:

::snap Eight weights on the marks of FP4 (after dividing by the scale 0.152)
range: -6.5, 6.5
levels: -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6
x: 2.77:hot, -0.86:hot, 6:hot, -3.82:hot, 0.46:hot, 1.65:hot, -2.37:hot, 4.22:hot
top: weight / scale
low: marks of FP4
::

Most weights of a real model lie close to zero, so this shape fits well.

## The scale makes the format
With such a coarse ruler everything depends on the scale. All new 4 bit formats are **block formats**: a small block of neighbours shares one scale.

::cells One block of NVFP4: 16 weights with 4 bits, and one scale with 8 bits
row Scale: 0.152:warm
row Weights 1 to 8: 3:ok, -1:ok, 6:ok, -4:ok, 0.5:ok, 1.5:ok, -2:ok, 4:ok
row Weights 9 to 16: 1:ok, 0:ok, -0.5:ok, 2:ok, -1.5:ok, 0.5:ok, 3:ok, -1:ok
note: 16 × 4 + 8 = 72 bits for 16 weights: 4.5 bits per weight.
::

::stack Two rival formats with 4 bits
cols: | MXFP4 (open standard) | NVFP4 (NVIDIA)
{plain} Block | 32 values | 16 values
{plain} Scale | only 1/4, 1/2, 1, 2, 4 ... | an FP8 number, much finer
{plain} Extra | nothing | one more scale for the whole table
{plain} Bits per weight | 4.25 | 4.5
{good} Error in our test | 11.8% | 9.5%
::

Our test: 262,144 random weights, average error compared with their size. The finer scale of NVFP4 and its smaller blocks pay off. NVIDIA reports at most 1 percent less quality than FP8 for a large model (DeepSeek-R1), with about 1.8 times less memory.

::bars Error of the same random weights in different formats (our test)
FP8 | 2.6% | 2.6 | good
INT8, scale per 256 | 0.7% | 0.7 | good
NVFP4 | 9.5% | 9.5 | warm
INT4, scale per 32 | 9.7% | 9.7 | warm
MXFP4 | 11.8% | 11.8 | hot
::

You see that INT8 is even more exact than FP8 here, because random weights have no giants. FP8 wins when there are [outliers](awq-smoothquant.html): its range is much larger, so it needs no calibration tricks. That is why FP8 is the easy choice for servers.

## Which card can calculate with it?
::stack Formats in the hardware
cols: Card | Year | Calculates with
{plain} NVIDIA A100 | 2020 | BF16, INT8
{tcp} NVIDIA H100, H200 | 2022 to 2024 | also FP8
{good} NVIDIA Blackwell (B200, GB200) | 2024 to 2025 | also FP4: NVFP4 and MXFP4
{good} AMD MI350 series | 2025 | FP8, MXFP6, MXFP4
{good} NVIDIA Rubin | 2026 | the same, with much more speed in NVFP4
::

If the card does not know the format, the weights can still be **stored** in it. They are turned into BF16 before the calculation. You then win memory and writing speed, but no calculating speed.

::flow The same 4 bit weights on two cards
4 bit weights:db@0,0 | turn into BF16:w@1,0 | H100 calculates in 16 bits:s@2,0
4 bit weights again:db@0,1 | Blackwell calculates in 4 bits:ok@2,1
4 bit weights > turn into BF16
turn into BF16 > H100 calculates in 16 bits
4 bit weights again > Blackwell calculates in 4 bits: directly
::

::bars Calculating speed of one GPU of a GB200 (thousand trillion operations per second)
FP16 | 2.5 | 2.5
FP8 | 5 | 5 | warm
NVFP4 | 10 | 10 | good
::

Half the bits, double the speed. This is the real reason why the whole industry goes to 4 bits.

## Models that are born small
gpt-oss came with weights in MXFP4 (2025). DeepSeek-V4 and Kimi K3 (2026) store their [experts](mixture-of-experts.html) in 4 bits and the more sensitive parts in 8 or 16 bits. These models were [trained with the rounding](quantization-kinds.html), so nothing has to be repaired afterwards.

## The extreme: 1.58 bits
Can a weight have only three values, −1, 0 and 1? A choice of three needs log₂ 3 = 1.58 bits. Models of the **BitNet** type are trained like that from the first day.

::matrix With −1, 0 and 1 a multiplication becomes plus, minus or nothing
[weights]
1, 0, -1, 1
op ×
[vector]
2.5
0.7
1.1
0.4
op =
[adding only]
2.5 − 1.1 + 0.4 = 1.8:ok
::

It saves a lot of energy, above all on normal processors. An open model with 2 billion weights showed in 2025 that it can keep up with others of its size. But you cannot turn a finished model into it, you must train it new, and there is no very large one yet.

```python
import numpy as np

marks = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
marks = np.concatenate([-marks[::-1], marks])         # all values of FP4
w = np.array([0.42, -0.13, 0.91, -0.58, 0.07, 0.25, -0.36, 0.64])
scale = np.abs(w).max() / 6
small = marks[np.abs(w[:, None] / scale - marks).argmin(1)]
print(small)                      # [ 3.  -1.   6.  -4.   0.5  1.5 -2.   4. ]
print((small * scale).round(2))   # [ 0.46 -0.15  0.91 -0.61  0.08  0.23 -0.3   0.61]
```

## The official words
| They say | It means |
| **Microscaling (MX)** | The family of formats in which small blocks share a scale |
| **Ternary weights** | Only −1, 0 and 1, as in the 1.58 bit models |
| **Dynamic range** | How far apart the smallest and the largest number are |
| **Native hardware support** | The card has units that calculate directly in this format |
| **NF4** | 4 bits with finer steps near zero. QLoRA uses it |

!! FP4 has only eight sizes: 0, 0.5, 1, 1.5, 2, 3, 4, 6. The scale of a small block gives them their meaning.
!! NVFP4: 16 values share an 8 bit scale, 4.5 bits per weight. MXFP4: 32 values, scale only a power of two.
!! A format brings calculating speed only if the card has units for it. Otherwise it saves only memory.

?? What does E4M3 mean?
4 bits for the exponent and 3 bits for the mantissa, plus the sign: the usual FP8.
?? Why does NVFP4 need 4.5 bits per weight?
16 weights share a scale of 8 bits: that is half a bit more for each.
?? Why is FP8 easier to use than INT8?
Its range is much larger, so outliers in the activations do less harm.
?? You load an NVFP4 model on an H100. What do you win?
Memory and faster writing. The calculation still runs in 16 bits.
?? Can you round a normal model to −1, 0 and 1?
No. Such models must be trained like that from the beginning.
