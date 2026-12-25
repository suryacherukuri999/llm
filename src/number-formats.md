title: Number formats: FP32, BF16, FP8, INT4
sum: A model with 70 billion numbers can need 282 GB or 35 GB. It depends only on how many bits you spend for each number. This page shows what these bits do.
words: floating point fp32 fp16 bf16 bfloat16 fp8 e4m3 fp4 nvfp4 mxfp4 int8 int4 precision range mantissa exponent sign bits bytes rounding overflow quantization
---
A computer stores numbers in bits, zeros and ones. More bits mean a more exact number, but also more memory and more to carry. For language models this choice is worth a lot of money, because there are billions of numbers.

> ex: How exactly do you write a price?|On the bill it says 3.14 euros. In a talk you say "about 3". Both are useful. For the tax office you need the cents, for a quick decision you do not. A model is similar: while it learns it needs the cents, while it answers "about 3" is often enough.

## How a decimal number is stored
Like in a science book: 6.5 is written as 1.625 × 2². Then three things are stored: the **sign** (plus or minus), the **exponent** (how large, here 2) and the **mantissa** (the exact digits, here .625).

::cells The number 6.5 in the format BF16: 1.625 × 2²
row Bits: 0:hot, 1:cool, 0:cool, 0:cool, 0:cool, 0:cool, 0:cool, 0:cool, 1:cool, 1:ok, 0:ok, 1:ok, 0:ok, 0:ok, 0:ok, 0:ok
brace 1-8: exponent, 129 − 127 = 2
brace 9-15: mantissa, .625
note: Red is the sign. The exponent is stored with 127 added, so that it is never negative.
::

- **More exponent bits**: a larger range. Very small and very large numbers fit.
- **More mantissa bits**: more exact numbers.

::fp Five formats and what their bits are used for
FP32 | 1 8 23 | exact to 7 digits, up to 10³⁸
FP16 | 1 5 10 | exact to 3 digits, only up to 65,504
BF16 | 1 8 7 | 2 to 3 digits, up to 10³⁸
FP8 | 1 4 3 | about 1 digit, up to 448
FP4 | 1 2 1 | only 0, 0.5, 1, 1.5, 2, 3, 4, 6
::

FP stands for floating point, the number behind it for the bits. BF16 is the "brain float", invented at Google Brain.

## What rounding does to a number
Take π = 3.14159 and save it in each format. You get the nearest number that exists there.

::stack The same number in five formats
cols: Format | You save 3.14159, you get | You save 0.02, you get
{good} FP32 | 3.1415927 | 0.02
{plain} FP16 | 3.140625 | 0.0200043
{plain} BF16 | 3.140625 | 0.0200195
{warm} FP8 | 3.25 | 0.0195
{hot} FP4 | 3 | 0
::

In FP4 the 0.02 is gone. That is why four bits never come alone: you always store a **scale** with them, a number that stretches the few steps over the range you need. For example, for every block of 16 weights one scale. How this works is the topic of [quantization](quantization.html).

## Whole numbers with a scale: INT8 and INT4
INT8 can only store whole numbers from −128 to 127, INT4 from −8 to 7. Together with a scale they can stand for decimal numbers too.

::snap Whole numbers from −8 to 7 with the scale 0.1: 0.33 becomes 3, and that means 0.3
range: -0.9, 0.8
levels: -0.8=-8, -0.7=-7, -0.6=-6, -0.5=-5, -0.4=-4, -0.3=-3, -0.2=-2, -0.1=-1, 0=0, 0.1=1, 0.2=2, 0.3=3, 0.4=4, 0.5=5, 0.6=6, 0.7=7
x: -0.63, -0.18, 0.33:hot, 0.52
top: the real weight
low: what is stored, one of 16 steps
::

## Why everybody uses BF16
FP16 and BF16 both need 2 bytes. FP16 is more exact, but it ends at 65,504. In a deep network some sums become larger than that. Then the result is "infinity" and everything after it is broken. BF16 gives up a little exactness and keeps the full range of FP32.

::stack 300 × 300 = 90,000 in two formats with 16 bits
cols: Format | Result | What happened
{hot} FP16 | infinity | larger than 65,504: an **overflow**
{good} BF16 | 90,112 | a bit wrong, but usable
::

The other side: near 1, BF16 knows only steps of 0.0078. So 1 + 0.001 stays 1. If you add many tiny numbers this way, they are all lost. That is why long sums and the notes of training are kept in FP32. Mixing formats like this is called **mixed precision**.

## What it means for memory
::bars The weights of a 70B model
FP32, 4 bytes each | 282 GB | 282 | hot
BF16, 2 bytes | 141 GB | 141
FP8 or INT8, 1 byte | 71 GB | 71
4 bit, half a byte | 35 GB | 35 | good
::

And it is not only the size. Half the bits also means half the bytes to carry for each token, and new cards calculate faster with small numbers. An H100 does 989 TFLOPS in BF16 and 1,979 in FP8.

::steps Which format where (2026)
Training | BF16 for the calculation, FP32 for the exact copy and long sums | new cards also FP8
Inference in data centres | BF16 or FP8. FP4 on the newest cards | NVFP4, MXFP4
Inference at home | 4 or 5 bits per weight | GGUF files
KV cache | BF16, sometimes FP8 | because it grows with every token
::

## See it yourself
```python
import numpy as np

print(np.float16(3.14159265))                      # 3.14
print(float(np.float16(3.14159265)))               # 3.140625
print(np.float16(300) * np.float16(300))           # inf
print(np.float32(300) * np.float32(300))           # 90000.0
print(np.float16(1) + np.float16(0.0001))          # 1.0

params = 70.55e9
for name, bits in [("FP32", 32), ("BF16", 16), ("FP8", 8), ("INT4", 4)]:
    print(name, round(params * bits / 8 / 1e9), "GB")   # 282, 141, 71, 35
```

> tip: The one calculation you need|Parameters × bits / 8 = bytes. 8 billion parameters with 4 bits are 4 GB. You will do this in nearly every interview.

## The official words
| They say | It means |
| **BFloat16** | The full name of BF16. The B comes from Google Brain |
| **E4M3, E5M2** | FP8 with 4 bits for the size and 3 for the digits, or with 5 and 2 |
| **Overflow, underflow** | The number is too large for the format, or so small that it becomes 0 |
| **Single precision, half precision** | FP32, and 16 bits |

!! A floating point number has a sign, an exponent for the range and a mantissa for the exactness.
!! BF16 has the range of FP32 with half the bytes. That is why it is the standard for language models.
!! Weights in GB are billions of parameters times bits divided by 8.

?? How many GB do the weights of a 32B model need in FP8?
32 GB: one byte per parameter.
?? What does the exponent decide, and what the mantissa?
The exponent decides the range, the mantissa how exact the number is.
?? Why can FP16 break a deep network?
Its largest number is 65,504. A larger result becomes infinity, and everything calculated with it is useless.
?? Why does INT4 need a scale?
It knows only the 16 whole numbers from −8 to 7. The scale says how large one step really is.
?? Why does a format with fewer bits also make inference faster?
Fewer bytes must be carried from memory for every token, and new cards calculate faster with small numbers.
