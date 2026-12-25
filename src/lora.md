title: LoRA and QLoRA: teach a big model on one card
sum: Leave all weights as they are and train two thin tables beside them. With half a percent of new numbers you give a model a new skill, on one card, in a file of 84 MB.
words: low-rank adaptation lora rank r alpha scaling adapter peft qlora nf4 dora prompt tuning adapters merge weights target modules learning rate parameter-efficient fine-tuning side road
---
A full [fine-tuning](fine-tuning.html) of an 8B model needs 128 GB of memory, and at the end you have a second model of 16 GB. For a small new skill that is a lot. In 2021 a paper from Microsoft asked: must really **all** numbers change? The answer was no, and the method is called **LoRA**, low-rank adaptation.

> ex: Notes on a transparent sheet|You want to add your remarks to an expensive book. You do not reprint it and you do not write in it. You lay a thin transparent sheet over the page and write on that. The book stays clean, the sheet weighs nothing, and for another reader you simply lay another sheet on top.

## The idea: a side road
A big table W stays frozen. Beside it runs a side road with two thin tables, first A, then B. Both results are added. Only A and B learn.

::flow One layer with LoRA
Vector in, 4,096 numbers:c@0,1 | W, frozen:s@1,0 | A, squeeze to 16 numbers:hl@1,2 | B, back to 4,096:hl@2,2 | Add both:ok@3,1
Vector in, 4,096 numbers > W, frozen
Vector in, 4,096 numbers > A, squeeze to 16 numbers
A, squeeze to 16 numbers > B, back to 4,096
W, frozen > Add both: 4,096 numbers
B, back to 4,096 > Add both
::

Why is that so small? W has 4,096 × 4,096 numbers, almost 17 million. A has 16 × 4,096 and B has 4,096 × 16, together 131,072.

::bars Numbers to learn for one table of 4,096 × 4,096
Everything | 16,777,216 | 16777216 | hot
LoRA with rank 64 | 524,288, that is 3.1% | 524288 | warm
LoRA with rank 16 | 131,072, that is 0.8% | 131072 | good
LoRA with rank 4 | 32,768, that is 0.2% | 32768 | good
::

The width of the narrow place, here 16, is the **rank** r.

## How can so few numbers change a whole table?
Multiply a column by a row, and you get a full table. It has a number in every place, but it is simple: every row is a multiple of the same row.

::matrix Rank 1: 4 + 4 numbers make a change for 16 places
[B]
1
0
2
−1
op ×
[A]
3, 0, −1, 2
op =
[change of W]
3:warm, 0, −1:warm, 2:warm
0, 0, 0, 0
6:hot, 0, −2:warm, 4:hot
−3:warm, 0, 1:warm, −2:warm
::

With rank 16 you add 16 such simple tables. That is not enough to **write** a finished table of a model ([pruning and low rank](pruning-low-rank.html) showed that). But it is enough to **change** it for a new task, because the change needed for one task is simple: a bit more of this style, a bit less of that habit.

### The start: no change at all
A starts with small random numbers, B starts with **zeros**. So the side road gives zero in the beginning, and the model works exactly as before. Then it moves away step by step.

::note The whole formula
output = W·x + (alpha / r) · B·(A·x) || W is frozen, A and B learn
alpha / r || a fixed volume knob for the side road, for example 32 / 16 = 2
B = 0 at the start || nothing changes before the first step
::

```python
import numpy as np

rng = np.random.default_rng(0)
d = 64
W = rng.normal(size=(d, d)) / 8                          # the frozen table
change = rng.normal(size=(d, 2)) @ rng.normal(size=(2, d)) / 8
goal = W + change                                        # what the new task needs

r, alpha, lr = 4, 8, 0.02
A = rng.normal(size=(r, d)) * 0.1                        # small random numbers
B = np.zeros((d, r))                                     # zeros: nothing changes yet

def model(x):
    return x @ W.T + (alpha / r) * (x @ A.T) @ B.T       # main road + side road

for step in range(101):
    x = rng.normal(size=(32, d))
    err = model(x) - x @ goal.T
    if step in (0, 5, 10, 20, 100):
        print(step, round(float((err ** 2).mean()), 3))  # 3.577  2.876  0.627  0.009  0.0
    gB = (alpha / r) * err.T @ (x @ A.T) / len(x)        # only A and B learn
    gA = (alpha / r) * (B.T @ err.T) @ x / len(x)
    A, B = A - lr * gA, B - lr * gB

merged = W + (alpha / r) * B @ A                         # melt the side road into W
print(np.allclose(model(x), x @ merged.T), W.size, A.size + B.size)   # True 4096 512
```

## How much memory does it save?
The frozen weights need no gradient, no exact copy and no notes of the optimizer. All that exists only for A and B. For the 8B model with rank 16 in all tables these are 42 million numbers, half a percent.

::bars Memory for training an 8B model (without the saved results of the texts)
Full fine-tuning | 128 GB | 128 | hot
LoRA, rank 16 | 16 + 0.7 GB | 16.7 | good
QLoRA | 4.5 + 0.7 GB | 5.2 | good
::

**QLoRA** (2023) goes one step further: the frozen weights are stored in [4 bits](quantization.html) and opened to 16 bits only at the moment of use. A and B stay exact. With it the authors trained a 65B model on a single card with 48 GB. It works because the side road learns to live with the small rounding errors.

## After the training: melt or keep
::flow Two ways to use the result
Trained A and B, 84 MB:c@0,0 | Melt into W once:s@1,0 | One normal model, no extra cost:ok@2,0
Keep beside W:w@1,1 | Many skills on one model:ok@2,1
Trained A and B, 84 MB > Melt into W once
Trained A and B, 84 MB > Keep beside W
Melt into W once > One normal model, no extra cost
Keep beside W > Many skills on one model
::

Melting means calculating W + (alpha / r)·B·A once. After that the model is as quick as the original. Keeping them apart costs a little time per token, but one card can serve [hundreds of customers](many-loras.html), each with its own small file.

## The settings
::stack What to choose
cols: Setting | Usual value | Remark
{good} Rank r | 8 to 64 | more rank = more room for what must be learned
{plain} alpha | r to 2 × r, or a fixed 32 | only a volume knob, leave it alone
{good} Where? | **all** big tables, also the feed-forward part | only attention was the old advice and is worse
{warm} Learning rate | about 10 times higher than for full training | often 1e-4 to 2e-4
{plain} Rounds | 1 to 3 | see [overfitting](fine-tuning.html)
::

The third and fourth line come from a large study of 2025 ("LoRA without regret", Thinking Machines). Its main result: for the usual amounts of fine-tuning data LoRA learns **as well as** full training. Only when there is more to learn than the small tables can hold does it fall behind:

::curve The small table is full at some point (typical shape)
x: examples read
y: loss
xr: 0, 10
yr: 0, 2.2
xt: 0=0, 5=many, 10=very many
yt: 0=0, 1=1, 2=2
line rank 4 [hot]: 0 2, 1 1.55, 2 1.3, 3 1.17, 4 1.11, 5 1.08, 6 1.06, 8 1.04, 10 1.03
line rank 256, or full [good]: 0 2, 1 1.54, 2 1.27, 3 1.09, 4 0.97, 5 0.88, 6 0.81, 8 0.7, 10 0.62
mark 3 1.17 a: rank 4 is full
::

::stack Relatives of LoRA
cols: Method | Idea
{good} LoRA | two thin tables beside each big one
{good} QLoRA | the same, with the frozen weights in 4 bits
{tcp} DoRA (2024) | trains the length and the direction of the weights separately, sometimes a bit better
{plain} Adapters (2019) | small extra layers **between** the old ones, cost time in every pass
{plain} Prompt tuning (2021) | learns only some invisible tokens in front of the prompt, very small, less able
::

When not LoRA? When the model must learn really much: a new language, a new field with billions of tokens. A study of 2024 put it in its title: LoRA learns less and forgets less. The second half is an advantage: the old skills stay.

> tip: Say it like this in an interview|"LoRA freezes the base weights and learns a low-rank update B times A for each weight matrix. With rank 16 that is about half a percent of the parameters, so gradients and optimizer states almost vanish. B starts at zero, so training starts from the original model. For serving I either merge it, with no overhead, or keep many adapters on one base model. QLoRA also stores the frozen base in 4 bits."

## The official words
| They say | It means |
| **Parameter-efficient fine-tuning (PEFT)** | Train only a few new numbers. The rest stays frozen |
| **Target modules** | The tables that get a side road |
| **Scaling factor (alpha)** | How strongly the side road counts |
| **NF4** | The 4 bit format in which QLoRA keeps the frozen weights |

!! LoRA trains two thin tables beside each frozen big one: W·x + (alpha / r)·B·(A·x).
!! Rank 16 on an 8B model: 42 million new numbers, a file of 84 MB, 17 GB instead of 128 GB for training.
!! Merged into the weights LoRA costs nothing at inference. Kept apart, one base model serves many customers.

?? Why does B start with zeros?
So that the side road gives zero and the model behaves exactly like the original before the first step.
?? What does the rank decide?
How many simple changes can be added up, so how much the adapter can learn. More rank also means more numbers.
?? Where does the memory saving come from?
Frozen weights need no gradients, no exact copy and no optimizer notes. Only the small tables have them.
?? What does QLoRA add?
The frozen weights are stored in 4 bits. A 65B model could be trained on one card with 48 GB.
?? When is full training better than LoRA?
When very much must be learned, such as a new language or a large new field.
