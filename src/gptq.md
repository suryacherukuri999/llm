title: GPTQ: round one weight, repair with the others
sum: Simple rounding looks at each weight alone. GPTQ looks at the result of the whole layer and lets later weights balance the errors of earlier ones. A small example that you can follow by hand.
words: gptq optimal brain quantization obq hessian post-training quantization one-shot calibration error compensation 4-bit 3-bit weight-only w4a16 opt-175b layer by layer
---
[Simple rounding](quantization.html) treats every weight alone: 1.4 becomes 1, finished. But nobody uses one weight alone. What counts is the **result** of the layer. **GPTQ** (2022) uses this freedom: if one weight was rounded down, others may be moved up a little, so that the result stays right.

> ex: Three friends pay a bill|Each should pay 1.40, 2.40 and 0.60, but they have only whole coins. If everybody rounds alone, they pay 1 + 2 + 1 = 4, and the first two are 0.80 short together. A clever waiter says: "You paid 0.40 too little, so your friend pays 3 instead of 2." The single amounts are more wrong, the sum is more right.

## An example with three weights
A tiny neuron has the weights 1.4, 2.4 and −0.6. Only whole numbers are allowed. We watched 200 example inputs and noticed: **input 1 and input 2 are nearly always equal** (they stand for similar things). Input 3 is independent.

::flow The neuron: inputs 1 and 2 nearly always have the same value
input 1:c@0,0 | input 2:c@0,1 | input 3:c@0,2
sum:hl@1,1 | output:ok@2,1
input 1 > sum: × 1.4
input 2 > sum: × 2.4
input 3 > sum: × −0.6
sum > output
::

Simple rounding gives 1, 2 and −1. The first two weights together were 3.8, now they are 3. Because their inputs are equal, 0.8 is missing in the result, every time.

GPTQ goes one by one:

::steps What GPTQ does with the three weights
Round weight 1 | 1.4 becomes 1. The error is 0.4 | too small now
Repair weight 2 | Its input is nearly the same, so it can take over: 2.4 + 0.375 = 2.775 | weight 3 stays
Round weight 2 | 2.775 becomes 3 | 0.225 too much
Repair weight 3 | Its input has nothing to do with it: −0.60 becomes −0.58 | nearly no change
Round weight 3 | −0.58 becomes −1 | finished
::

::matrix Three versions of the same neuron
[original]
rows: weight 1, weight 2, weight 3, 1 + 2 together
1.4
2.4
-0.6
3.8:cool
op ,
[simple rounding]
1
2
-1
3:hot
op ,
[GPTQ]
1
3
-1
4:ok
note: Error of the output on the 200 examples: 0.85 with simple rounding, 0.52 with GPTQ.
::

The weight 2.4 became 3. Seen alone that is a **worse** rounding. But the output is much better. And this is the whole idea.

## Where does it know which weights can help?
From the examples. GPTQ sends some calibration texts through the model and notes for each layer which inputs appear together. This gives a table: how similar is input i to input j? (Its name is the Hessian matrix. For a linear layer it is simply Xᵀ × X.)

::matrix The table of our example: high numbers = these inputs move together
[how similar] heat max=1.2
cols: input 1, input 2, input 3
rows: input 1, input 2, input 3
0.91, 0.88, -0.07
0.88, 0.94, -0.08
-0.07, -0.08, 1.18
note: 1 and 2 are nearly twins (0.88), so weight 2 can repair the error of weight 1. Input 3 cannot help.
::

## The whole model
::flow GPTQ goes through the model layer by layer
128 example texts:c@0,0 | Inputs of layer 1:s@1,0 | Table of similarity:s@2,0
Next layer:x@0,1 | Rounded layer 1:ok@1,1 | Round one column, repair the rest:hl@2,1
128 example texts > Inputs of layer 1
Inputs of layer 1 > Table of similarity
Table of similarity > Round one column, repair the rest
Round one column, repair the rest > Rounded layer 1
Rounded layer 1 > Next layer: its real output
::

The next layer gets the output of the **rounded** layer, so it can also react to errors from before. No training is needed, and the labels of the examples do not matter. In the paper a model with 175 billion parameters needed about 4 hours on one GPU, and it went down to 3 or 4 bits with hardly any loss.

::bars Error of the output of a layer in our test (128 inputs, 64 outputs)
4 bits, simple rounding | 12.6% | 12.6 | hot
4 bits, GPTQ | 4.5% | 4.5 | good
3 bits, simple rounding | 28.6% | 28.6 | hot
3 bits, GPTQ | 10.5% | 10.5 | good
::

GPTQ with 3 bits is better than simple rounding with 4 bits. Interesting: the single weights moved **more** than with simple rounding (16% against 12%). Only the results moved less.

## In Python
```python
import numpy as np

rng = np.random.default_rng(1)
twin = rng.normal(size=(200, 1))
X = np.hstack([twin + 0.2 * rng.normal(size=(200, 1)),      # inputs 1 and 2 are similar
               twin + 0.2 * rng.normal(size=(200, 1)),
               rng.normal(size=(200, 1))])
w = np.array([1.4, 2.4, -0.6])
H = X.T @ X / len(X)                                        # which inputs move together?

def gptq(w, H):
    w, q = w.copy(), np.zeros(len(w))
    for i in range(len(w)):
        q[i] = np.round(w[i])                               # round one weight
        if i + 1 < len(w):
            inv = np.linalg.inv(H[i:, i:])
            w[i + 1:] -= (w[i] - q[i]) * inv[0, 1:] / inv[0, 0]   # the others repair
    return q

error = lambda q: np.sqrt(((X @ (q - w)) ** 2).mean()).round(2)
print(np.round(w), error(np.round(w)))                      # [ 1.  2. -1.] 0.85
print(gptq(w, H), error(gptq(w, H)))                        # [ 1.  3. -1.] 0.52
```

The real program does the same with whole columns of the weight table at once, with a scale for each group of weights, and with a clever trick to avoid calculating the inverse again in every step.

## Good and bad sides
::stack GPTQ in practice
cols: | What
{good} Good | very small errors at 4 bits, no training, one afternoon of work
{good} Good | also for 8 bits and for mixtures (llm-compressor, a tool from the vLLM project, uses it)
{warm} Careful | it learns from the examples: wrong examples, wrong repairs
{warm} Careful | only weights. For activations you need [something else](awq-smoothquant.html)
{plain} Settings | bits, group size (128), number of examples (128 to 512), order of the columns
::

> tip: Say it like this in an interview|"GPTQ quantizes a layer column by column. After rounding one column it changes the columns that are not rounded yet, so that the output of the layer stays the same on calibration data. Which columns can compensate comes from XᵀX, the Hessian of the squared error. It needs no backpropagation and gives good 4 bit weights."

## The official words
| They say | It means |
| **Post-training quantization (PTQ)** | A finished model is rounded, without new training |
| **W4A16** | Weights with 4 bits, calculating with 16 bits |
| **One-shot** | One look at some example texts is enough |
| **Optimal Brain Quantization (OBQ)** | The slower method from which GPTQ was made |

!! GPTQ keeps the output of a layer right, not the single weights.
!! It rounds one column after the other, and the remaining columns balance the error.
!! It needs example texts, but no training and no labels.

?? Why is 3 a good value for a weight of 2.4 in the example?
The first weight lost 0.4, and its input is nearly the same. Together 4 is closer to 3.8 than 3 is.
?? What does GPTQ learn from the calibration texts?
Which inputs of a layer appear together, so which weights can take over errors of others.
?? Why does the next layer get the output of the rounded layer?
Then it can already react to the errors that will really happen.
?? Can weight 3 repair an error of weight 1 if their inputs are independent?
No. Then a change would only add a new error.
?? What is not made smaller by GPTQ?
The activations and the KV cache. It is a method for weights.
