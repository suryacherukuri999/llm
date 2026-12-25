title: Gradient descent: how the numbers get better
sum: The loss says how wrong the model was. The gradient says which way to turn each of its billions of numbers. You can follow it by hand with one number, and with 8 billion it is exactly the same.
words: backpropagation backward pass chain rule learning rate optimizer sgd momentum adam adamw muon warmup cosine schedule gradient clipping loss spike mini-batch step weight decay convergence
---
After one guess we know the [loss](next-token-loss.html): how wrong the model was. But a model has billions of weights. Which of them must change, in which direction, and how much? The answer is **gradient descent**, and it is much simpler than its name.

> ex: Down a hill in the fog|You stand on a hill and want to go down, but the fog is so thick that you see nothing. You can feel with your feet which way the ground falls. So you make a small step that way, feel again, make the next step. You never see the valley, but you arrive.

## One weight, by hand
A tiny model for the price of apples: `price = w × kilos`. The truth: 3 kilos cost 12 dollars. The model starts with w = 2 and says 6. The error is −6, and as loss we take its square, 36.

::curve The loss for every possible w: a valley with its lowest point at 4
x: w
y: loss
xr: 1, 7
yr: 0, 82
xt: 1=1, 2=2, 3=3, 4=4, 5=5, 6=6, 7=7
yt: 0=0, 20=20, 40=40, 60=60, 80=80
line loss: 1 81, 1.25 68.06, 1.5 56.25, 1.75 45.56, 2 36, 2.25 27.56, 2.5 20.25, 2.75 14.06, 3 9, 3.25 5.06, 3.5 2.25, 3.75 0.56, 4 0, 4.25 0.56, 4.5 2.25, 4.75 5.06, 5 9, 5.25 14.06, 5.5 20.25, 5.75 27.56, 6 36, 6.25 45.56, 6.5 56.25, 6.75 68.06, 7 81
mark 2 36 r: start
mark 2.72 14.75 r: step 1
mark 3.18 6.04 ar: step 2
mark 4 0 a: goal
::

The **gradient** is the slope at the place where we stand: how fast the loss changes if w grows a little. Here it is 2 × error × kilos = 2 × (−6) × 3 = −36. Minus means: a bigger w makes the loss smaller. So we go against the gradient:

::note The one formula of learning
new w = old w − learning rate × gradient || for every weight, in every step
2.72 = 2 − 0.02 × (−36) || our first step, with learning rate 0.02
::

::matrix Five steps with learning rate 0.02
[ ]
cols: w, model says, loss, gradient
rows: start, step 1, step 2, step 3, step 4, step 5
2.00, 6.00, 36.00:hot, −36.0
2.72, 8.16, 14.75:warm, −23.0
3.18, 9.54, 6.04, −14.7
3.48, 10.43, 2.47, −9.4
3.66, 10.99, 1.01, −6.0
3.79, 11.36, 0.42:ok, −3.9
note: The steps get smaller by themselves, because the valley gets flatter.
::

## How long is a step?
The **learning rate** is the most important setting in all of training.

::curve The same start with three learning rates
x: step
y: w
xr: 0, 6
yr: 0, 7.4
xt: 0=0, 1=1, 2=2, 3=3, 4=4, 5=5, 6=6
yt: 0=0, 2=2, 4=4 (right), 6=6
line 0.115, too large [hot]: 0 2, 1 6.14, 2 1.71, 3 6.45, 4 1.38, 5 6.81, 6 1
line 0.05, good [good]: 0 2, 1 3.8, 2 3.98, 3 4, 4 4, 5 4, 6 4
line 0.005, too small [dim]: 0 2, 1 2.18, 2 2.34, 3 2.49, 4 2.63, 5 2.75, 6 2.86
::

Too small: it takes for ever. Too large: each step jumps over the valley and lands higher than before. The loss explodes.

## Billions of weights: pass the blame back
A real model is a long chain: the result of one block is the input of the next. How guilty is a weight in block 1? The trick is called **backpropagation**: start at the end and hand the blame back, one step after the other. A chain with two weights shows all of it:

::flow Forward: calculate and keep the results
x = 2:c@0,0 | × 3:s@1,0 | × 0.5:s@2,0 | loss 4:hl@3,0
x = 2 > × 3
× 3 > × 0.5: 6
× 0.5 > loss 4: 3, goal 5
::

::flow Backward: hand the blame back
gradient of the 3 is −4:ok@1,1 | gradient of the 0.5 is −24:ok@2,1
× 3:s@1,0 | × 0.5:s@2,0 | 2 × (3 − 5):hl@3,0
2 × (3 − 5) => × 0.5: −4
× 0.5 => × 3: −4 × 0.5 = −2
× 0.5 > gradient of the 0.5 is −24: −4 × 6
× 3 > gradient of the 3 is −4: −2 × 2
::

Each station does two things. It multiplies the blame with its **input** (the kept result) and gets the gradient of its own weight. And it multiplies the blame with its **weight** and hands it to the station before.

```python
def loss(w1, w2, x=2.0, goal=5.0):
    return (x * w1 * w2 - goal) ** 2

x, w1, w2 = 2.0, 3.0, 0.5
h = x * w1                     # 6     forward: keep the results
y = h * w2                     # 3
blame = 2 * (y - 5.0)          # -4    backward: start at the end
dw2 = blame * h                # -24
blame = blame * w2             # -2    handed back
dw1 = blame * x                # -4

e = 1e-6                       # test: move each weight a tiny bit
print(dw1, round((loss(w1 + e, w2) - loss(w1 - e, w2)) / (2 * e), 3))     # -4.0 -4.0
print(dw2, round((loss(w1, w2 + e) - loss(w1, w2 - e)) / (2 * e), 3))     # -24.0 -24.0
```

Two things follow for real models. All results of the forward pass must be **kept** until the way back, which costs [a lot of memory](zero-fsdp.html). And the way back has twice the work of the way there, so training a token costs about **three times** a forward pass: 6 calculations per parameter instead of 2.

## The training loop
One step does not use all texts of the world, that would take months. It takes a random handful, a **batch**, and the average gradient of the batch. This direction is a bit shaky, but good enough.

::flow One training step, repeated about a million times
Batch of texts:c@0,0 | Forward pass:s@1,0 | Loss:p@2,0
Change all weights a little:ok@0,1 | Optimizer:w@1,1 | Backward pass:hl@2,1
Batch of texts > Forward pass
Forward pass > Loss
Loss => Backward pass
Backward pass > Optimizer: gradients
Optimizer > Change all weights a little
Change all weights a little ~> Batch of texts: next batch
::

For Llama 3.1 405B a batch had up to 16 million tokens. 15.6 trillion tokens are then about one million steps.

## Better steps: Adam
Some weights sit in a steep valley, others in a very flat one. One learning rate cannot suit both. **Adam** keeps two notes for every weight: the average of the last gradients (which way?) and the average of their squares (how strong?). It divides one by the other, and each weight gets steps of a sensible size.

```python
import numpy as np

def grad(w):                       # steep in the first direction, flat in the second
    return np.array([200.0, 0.2]) * (w - 4)

w = np.array([2.0, 2.0])
for _ in range(200):               # plain gradient descent
    w = w - 0.009 * grad(w)
print(w.round(2))                  # [4.   2.61]   the flat one has hardly moved

w, m, v = np.array([2.0, 2.0]), np.zeros(2), np.zeros(2)
for t in range(1, 201):            # Adam
    g = grad(w)
    m = 0.9 * m + 0.1 * g          # note 1: the usual direction
    v = 0.999 * v + 0.001 * g * g  # note 2: the usual strength
    w = w - 0.05 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
print(w.round(2))                  # [4. 4.]
```

::stack The program that makes the steps is the optimizer
cols: Optimizer | Idea | Extra numbers per weight
{plain} SGD | learning rate × gradient, nothing else | 0
{plain} SGD with momentum | keep some of the last direction, like a rolling ball | 1
{good} AdamW | Adam, and each step pulls all weights a little towards 0 (weight decay) | 2
{warm} Muon (2024) | looks at a whole table and makes the step equally strong in all directions | 1
::

AdamW was the standard for years. Muon needed about half the computing for the same loss in a study of 2025, and large models such as Kimi K2 and DeepSeek-V4 use it for their big tables.

## The learning rate changes over time
::curve Learning rate of Llama 3.1 405B: warm up, then a slow curve down
x: step
y: learning rate × 100,000
xr: 0, 1200000
yr: 0, 11
xt: 8000=8000, 300000=300 000, 600000=600 000, 900000=900 000, 1200000=1.2 million
yt: 0=0, 2=2, 4=4, 6=6, 8=8
line rate [hot]: 0 0, 8000 8, 100000 7.88, 200000 7.5, 300000 6.88, 400000 6.07, 500000 5.11, 600000 4.08, 700000 3.05, 800000 2.08, 900000 1.25, 1000000 0.62, 1100000 0.22, 1200000 0.08
mark 8000 8 ar: after 8,000 steps of warm-up
::

**Warm-up**: at the start the gradients are wild and the notes of Adam still empty, so begin with tiny steps. **Cosine decay**: at the end small steps, to settle on the ground of the valley. And if one bad batch gives a giant gradient, it is shortened to a fixed length. This **gradient clipping** protects weeks of work from a sudden jump of the loss.

> tip: Say it like this in an interview|"The backward pass uses the chain rule to get the gradient of the loss for every weight. It costs about twice the forward pass and needs the saved activations. The optimizer, usually AdamW, keeps a running mean and variance per weight, so that is two more numbers per parameter. For stability you use warm-up, cosine decay and gradient clipping."

## The official words
| They say | It means |
| **Mini-batch** | The small group of texts for one step |
| **Stochastic gradient descent (SGD)** | Every step is calculated from a small random group |
| **Learning rate schedule** | The size of the steps changes: it grows first and shrinks later |
| **Convergence** | The loss hardly falls any more |
| **Loss spike** | The loss suddenly jumps up |

!! The gradient says for each weight which way and how strongly the loss changes. We make a small step against it.
!! Training a token costs about 6 calculations per parameter: 2 forward and 4 backward.
!! Adam keeps two notes per weight, so each weight gets its own step size. The price is memory.

?? What does a negative gradient mean?
The loss gets smaller if this weight gets bigger. So the weight is increased.
?? What happens with a learning rate that is too large?
The steps jump over the valley, the loss grows and may become infinite.
?? Why must the results of the forward pass be kept?
The gradient of a weight is the blame from behind times its input. That input was calculated in the forward pass.
?? Why does Adam need more memory than plain gradient descent?
It stores two extra numbers for every weight: the average gradient and the average squared gradient.
?? What is warm-up good for?
At the start the gradients are wild and Adam's averages are not reliable yet. Small first steps keep the training stable.
