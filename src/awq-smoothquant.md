title: AWQ and SmoothQuant: protect what is important
sum: A few channels in every LLM carry huge numbers. AWQ protects the weights behind them, SmoothQuant takes the pressure from the activations. Both use the same small trick with a factor.
words: awq smoothquant activation-aware weight quantization outliers massive activations salient channels scaling w4a16 w8a8 llm.int8 quarot spinquant rotation calibration
---
In every layer of an LLM most of the numbers that flow through are small. But a few channels (places in the vector) are **always huge**, 50 or 100 times larger than the others. These outliers make trouble in two ways, and there is one famous method for each.

> ex: Moving house|Most of your things are cheap plates. Three glasses are worth more than everything else together. A good mover puts a lot of paper around these three glasses and simply stacks the plates. AWQ finds the glasses.

## The trick: multiply here, divide there
A layer calculates input × weight. If you double a weight and halve its input, **the result is exactly the same**. This costs nothing and can be prepared once. Both methods use this freedom to bring the numbers into a form that survives the rounding.

::note Nothing changes for the result
9.0 × 0.42 = 3.78 || before
(9.0 / 1.5) × (0.42 × 1.5) = 6.0 × 0.63 = 3.78 || the same with a factor of 1.5
::

## AWQ: save the important weights
**AWQ** (activation-aware weight quantization, 2023) makes only the **weights** small, usually to 4 bits. Its question is: which weights must stay exact? Not the biggest ones, but those whose **input** is big. An error of 0.1 behind an input of 9 becomes an error of 0.9. Behind an input of 0.5 nobody notices it. The authors found: protecting the most important 1% of the weights removes most of the damage.

An example with four weights and a very coarse ruler (3 bits: −3 to 3, one step is 0.3):

::matrix Simple rounding: the error hits the most important input
[input]
rows: a, b, c, d
9.0:hot
0.8
1.1
0.5
op ,
[weight]
0.42
-0.90
0.55
0.18
op →
[rounded]
0.30:hot
-0.90
0.60
0.30
op →
[error in the result]
1.08:hot
0.00
0.05
0.06
note: 0.42 became 0.30. The input 9.0 makes a big error out of it: 9.0 × 0.12 = 1.08.
::

Now multiply weight a by 1.5 before the rounding, and divide its input by 1.5:

::matrix AWQ: a factor for the important channel
[input / factor]
rows: a, b, c, d
6.0:ok
0.8
1.1
0.5
op ,
[weight × factor]
0.63:ok
-0.90
0.55
0.18
op →
[rounded]
0.60:ok
-0.90
0.60
0.30
op →
[error in the result]
0.18:ok
0.00
0.05
0.06
note: 0.63 becomes 0.60, only 0.03 wrong. The error in the result falls from 1.08 to 0.18.
::

A larger number uses the marks of the ruler better. If you make **all** weights larger, nothing is won, because the ruler grows with them. It works only for a few channels. AWQ tries several factors for each channel and keeps the best one. The other weights pay a little for it.

::bars Total error of the four products
Simple rounding | 1.20 | 1.2 | hot
AWQ with factor 1.5 | 0.30 | 0.3 | good
::

## SmoothQuant: calm the activations
If you also want the **activations** in 8 bits ([W8A8](quantization-kinds.html)), the outliers hurt more: the ruler of the whole vector must reach up to the giant.

::snap One giant and many small values: with 8 bits one step is 0.63, so −0.3 becomes 0
range: -4, 4
levels: -3.78, -3.15, -2.52, -1.89, -1.26=-2, -0.63=-1, 0=0, 0.63=1, 1.26=2, 1.89, 2.52, 3.15, 3.78
x: 1.2:hot, -0.3:hot, -0.7:hot, 0.9:hot
top: small values
low: marks near 0
::

The giant (80.0) stands far outside this picture. All others share a few marks near zero. **SmoothQuant** (2022) moves the difficulty: it divides each channel of the activations by its own factor and multiplies the weights of this channel by the same factor. Weights are easy to round, so they can carry a part of the burden.

::matrix The same product, before and after smoothing
[activations]
80.0:hot, 1.2, -0.3
-64.0:hot, -0.7, 0.9
op / factors
[factors]
63.2, 1.2, 1.0
op =
[smooth]
1.26:ok, 0.98:ok, -0.30:ok
-1.01:ok, -0.57:ok, 0.90:ok
br
[weights]
0.02, -0.01
0.80, -0.50
0.40, 0.90
op × factors →
[weights now]
1.26:cool, -0.63:cool
0.98:cool, -0.61:cool
0.40:cool, 0.90:cool
note: The product of both tables is exactly the same as before. But now all numbers have a similar size.
::

::bars Largest error of the result in this example (8 bits for everything)
Without smoothing | 0.47 | 0.469 | hot
With smoothing | 0.008 | 0.008 | good
::

```python
import numpy as np

X = np.array([[80.0, 1.2, -0.3], [-64.0, -0.7, 0.9]])        # activations
W = np.array([[0.02, -0.01], [0.8, -0.5], [0.4, 0.9]])       # weights

def bits8(m, axis=None):                                     # round to 8 bits
    step = np.abs(m).max(axis) / 127
    return np.round(m / step) * step

s = np.sqrt(np.abs(X).max(0) / np.abs(W).max(1))             # a factor per channel
before = bits8(X) @ bits8(W, 0)
after = bits8(X / s) @ bits8(W * s[:, None], 0)
print(np.abs(before - X @ W).max().round(3))                 # 0.469
print(np.abs(after - X @ W).max().round(3))                  # 0.008
```

The factors are found once with example texts. In the model they disappear: they are multiplied into the [norm](residuals-and-norms.html) that comes before the layer. So the finished model has no extra work.

## The family of methods
::stack Four famous ideas against rounding errors
cols: Method | Idea | Typical use
{hot} [GPTQ](gptq.html) | later weights repair the errors of earlier ones | weights in 4 bits
{good} AWQ | a factor for the channels with big inputs | weights in 4 bits
{tcp} SmoothQuant | move the difficulty from activations to weights | everything in 8 bits
{app} QuaRot, SpinQuant | rotate the vectors, so that a giant is spread over all channels | everything in 4 bits
::

> note: Rotation|A rotation changes no length and no angle, so the model can calculate with rotated vectors as well. A vector (80, 0, 0, 0) can become (40, 40, 40, 40): the giant is gone, without any loss.

AWQ or GPTQ? In tests both are close together. AWQ suffers a bit less when the real texts differ from the examples, because it learns only a few factors. In the end you test both with your own tasks.

## The official words
| They say | It means |
| **Massive activations** | A name for the most extreme of these giants |
| **Salient weights** | The important weights, which stand behind the large inputs |
| **Calibration data** | The example texts on which the inputs are measured |
| **W4A16** | Weights with 4 bits, activations with 16 |
| **LLM.int8()** | An older way: the channels with giants simply stay in 16 bits |

!! Outliers in the activations are the main problem of LLM quantization.
!! AWQ multiplies the weights behind big inputs by a factor before rounding. SmoothQuant divides big activation channels and lets the weights carry the factor.
!! Both change nothing in the exact result, only in the size of the rounding errors.

?? Which weights does AWQ protect?
Those with a big input, because there a small error becomes a big one.
?? Why does it not help to multiply all weights by 2?
The ruler gets twice as long too, so the rounding is as coarse as before.
?? Why do outliers hurt when activations are stored in 8 bits?
One giant makes the steps so big that many small values become 0.
?? How can dividing the activations keep the result the same?
The weights of the same channel are multiplied by the same factor.
?? What does a rotation do with an outlier?
It spreads the big value over many channels, so no channel is extreme.
