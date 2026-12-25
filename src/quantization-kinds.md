title: Kinds of quantization: what, when and how
sum: W4A16, W8A8, static, dynamic, PTQ, QAT, per channel. Six questions bring order into the words, and then you can read every model card.
words: quantization types w4a16 w8a8 weight-only activation quantization ptq qat post-training quantization aware training static dynamic calibration symmetric asymmetric zero point per tensor per channel per group fake quantization
---
On Hugging Face you find the same model as FP8, INT8, W4A16, AWQ, NVFP4 and more. It looks like chaos. But every method only answers the same six questions in a different way.

> ex: Ordering a pizza|The menu has 40 names, but behind them are few questions: which dough, which sauce, which cheese, what on top? If you know the questions, you can read every menu in the world.

## Question 1: what is made smaller?
::stack Three things can have fewer bits
cols: What | Example name | What you win
{good} Only the **weights** | W4A16 | less memory, faster writing
{tcp} Weights **and activations** | W8A8, FP8 | also faster calculating, so faster reading
{warm} The **KV cache** | KV in FP8 | twice as many users
::

**Activations** are the vectors that flow through the model while it works. The code in the names is simple: **W4A16** means weights in 4 bits, activations in 16 bits. The calculation itself then runs in 16 bits. With **W8A8** the units really calculate in 8 bits, and an H100 can do that twice as fast (1,979 instead of 989 trillion operations per second).

::flow Which one for whom?
Few users, one card:c@0,0 | W4A16:ok@1,0 | writing is limited by memory:x@2,0
Many users, long questions:c@0,1 | W8A8 or FP8:ok@1,1 | calculating must be fast too:x@2,1
Few users, one card > W4A16
W4A16 > writing is limited by memory: because
Many users, long questions > W8A8 or FP8
W8A8 or FP8 > calculating must be fast too: because
::

A large test in 2024 with more than 500,000 checks on the Llama 3.1 models came to the same result: FP8 was practically without loss, well made INT8 lost 1 to 3 percent, and 4 bit weights were better than most people had expected.

## Question 2: with or without a zero point?
Weights lie around zero, half negative, half positive. There the ruler can go from −7 to 7: **symmetric**. Some activations are nearly always positive. Then half of the marks would be wasted. **Asymmetric** quantization shifts the ruler: it stores one more number, the **zero point**.

::snap Symmetric: the marks on the left side are never used
range: -6.2, 6.2
levels: -5.8=-7, -4.97, -4.14, -3.31=-4, -2.49, -1.66, -0.83, 0=0, 0.83, 1.66, 2.49, 3.31=4, 4.14, 4.97, 5.8=7
x: 0.1:hot, 3.2:hot, 1.5:hot, -0.2:hot, 2.7:hot, 0.8:hot, 5.8:hot
top: values
low: 15 marks
::

::snap Asymmetric: all 16 marks lie where the values are
range: -0.7, 6.3
levels: 0=0, 0.4, 0.8=2, 1.2, 1.6=4, 2.0, 2.4=6, 2.8, 3.2=8, 3.6, 4.0=10, 4.4, 4.8=12, 5.2, 5.6, 6.0=15
x: 0.1:ok, 3.2:ok, 1.5:ok, -0.2:ok, 2.7:ok, 0.8:ok, 5.8:ok
top: values
low: 16 marks
::

The steps are 0.4 instead of 0.83, so the errors are about half as big. The price is a little more calculating.

## Question 3: how many values share one scale?
::matrix The same table of weights with three kinds of scales (one colour = one scale)
[per tensor] tight
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
:cool, :cool, :cool, :cool
op ,
[per channel] tight
:cool, :cool, :cool, :cool
:warm, :warm, :warm, :warm
:ok, :ok, :ok, :ok
:hot, :hot, :hot, :hot
op ,
[per group] tight
:cool, :cool, :warm, :warm
:ok, :ok, :hot, :hot
:new, :new, :cool, :cool
:warm, :warm, :ok, :ok
note: 1 scale, 4 scales, 8 scales. More scales mean smaller errors, but more to store and to calculate.
::

For 8 bits one scale per row (**per channel**) is enough. For 4 bits you take **groups** of 32 or 128 weights.

## Question 4: when are the scales of the activations found?
The weights are known before. But the activations are different for every text.

- **Static**: before the start you send a few hundred example texts through the model and write down how large the values become. This is called **calibration**. The scales are then fixed. Quick at work.
- **Dynamic**: the scale is measured new for every text, during the work. No examples needed, a bit slower.

> warn: Good examples|If you calibrate with English news and the users send Python code in Turkish, the scales do not fit. Take examples that look like your real traffic. 128 to 512 texts are usual.

## Question 5: after or during the training?
::flow Two ways to a small model
Finished model:c@0,0 | Round and repair, minutes to hours:hl@1,0 | PTQ model:ok@2,0
Model in training:c@0,1 | Train with rounded weights:w@1,1 | QAT model:ok@2,1
Finished model > Round and repair, minutes to hours
Round and repair, minutes to hours > PTQ model
Model in training > Train with rounded weights
Train with rounded weights > QAT model
::

- **PTQ** (post-training quantization): the model is finished, you round it afterwards. Cheap, needs only a few examples. [GPTQ, AWQ and SmoothQuant](gptq.html) belong here.
- **QAT** (quantization-aware training): the model is trained for a while with rounded weights, so it learns to live with the errors. More expensive, but the best quality at 4 bits and below. gpt-oss and Kimi K3 were published in a 4 bit format in this way.

How can a model learn through a rounding step? Rounding has no useful slope: a tiny change does nothing, then it jumps. The trick: in the forward pass you round, in the backward pass you **pretend** that nothing was rounded. This is called a straight-through estimator.

## Question 6: which numbers?
Whole numbers (INT8, INT4) have equal steps. Small floating point numbers (FP8, FP4, NF4) have fine steps near zero and coarse steps far away. Since most weights are close to zero, that fits well. More about this in [low-bit formats](low-bit-formats.html).

::stack Reading a model card
cols: You read | It means
{plain} Llama-3.1-8B-Instruct-FP8 | weights and activations in 8 bit floating point
{plain} ...-W4A16-AWQ | weights 4 bits, activations 16, made with AWQ
{plain} ...-INT8, group: channel, symmetric | whole numbers, one scale per row, no zero point
{plain} ...-NVFP4 | 4 bit floating point with a scale for 16 values, for new NVIDIA cards
{plain} ...-Q4_K_M.gguf | about 4.9 bits, a [GGUF file](gguf.html) for llama.cpp and Ollama
::

```python
import numpy as np

x = np.random.default_rng(0).normal(size=10_000) * 3
a = x / (1 + np.exp(-x))                         # activations after SiLU: hardly below 0
s = np.abs(a).max() / 7                          # symmetric: marks from -7 to 7
one = np.round(a / s) * s
step = (a.max() - a.min()) / 15                  # asymmetric: marks from 0 to 15
zero = round(-a.min() / step)
two = (np.clip(np.round(a / step) + zero, 0, 15) - zero) * step
print(np.abs(one - a).mean().round(2), np.abs(two - a).mean().round(2))   # 0.27 0.17
```

With the same 4 bits the shifted ruler makes about a third less error.

## The official words
| They say | It means |
| **Fake quantization** | Round in the training, but go on calculating with exact numbers |
| **Static quantization, dynamic quantization** | The scales are fixed before, or chosen anew for each input |
| **Weight-only quantization** | Only the weights are small. The calculating stays in 16 bits |

!! W4A16 means: weights in 4 bits, activations in 16 bits. The first number saves memory, the second one saves calculating.
!! PTQ rounds a finished model, QAT trains with rounded weights and is better but more expensive.
!! Smaller groups for one scale give smaller errors. 4 bits need groups, 8 bits are fine with one scale per row.

?? What does W8A8 give you that W4A16 does not?
Faster calculating, because the units work in 8 bits. That helps reading long prompts and big batches.
?? What is a zero point good for?
It shifts the ruler, so that no marks are wasted when the values are mostly positive.
?? What happens during calibration?
Example texts run through the model, and the size of the activations is noted to choose the scales.
?? When is QAT worth the money?
When you need 4 bits or less with the best quality, and you can afford more training.
?? Why must calibration texts be similar to the real traffic?
Otherwise the scales do not fit the values that really appear.
