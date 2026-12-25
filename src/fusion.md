title: Layer fusion: several steps in one go
sum: Many small operations each fetch their numbers from memory and bring them back. Fused together they make the trip only once. What is fused in an LLM, and how to explain it in an interview.
words: layer fusion operator fusion kernel fusion conv bn relu batchnorm folding fused qkv gate up projection kernel launch overhead memory bandwidth elementwise loop fusion vertical horizontal
---
A model is a long list of small operations: multiply, add, divide, take the square root, multiply again. On a graphics card each operation is a small program of its own, a **kernel**. It fetches its input from the memory, calculates, and writes the result back. **Fusion** means: put several operations into one kernel.

> ex: Tidying up after dinner|You can carry the plates to the kitchen, go back, carry the glasses, go back, carry the spoons. Or you take everything on one tray. The work in the kitchen is the same. Only the walking is less.

## The problem: walking, not working
Four simple steps on a big list of numbers: times 2, plus 1, cut off negative values, times 0.5.

::lanes Four kernels, or one fused kernel
x: 0, 2, 4, 6, 8, 10, 12
lane Separate :: 0-0.5 get:hot; 0.5-1 × 2:ok; 1-1.5 put:hot; 1.5-2 get:hot; 2-2.5 + 1:ok; 2.5-3 put:hot; 3-3.5 get:hot; 3.5-4 cut:ok; 4-4.5 put:hot; 4.5-5 ...:hot
lane Fused :: 0-0.5 get:hot; 0.5-1 × 2:ok; 1-1.5 + 1:ok; 1.5-2 cut:ok; 2-2.6 × 0.5:ok; 2.6-3.1 put:hot
::

You know from [the memory lesson](memory-bound.html) that the red parts (get and put) take nearly all of the time for such simple steps. Separately there are 4 trips there and 4 back. Fused there is 1 there and 1 back.

::flow The numbers stay close to the units
Memory of the card:db@0,0 | × 2, + 1, cut, × 0.5:hl@1,0 | Memory again:db@2,0
Memory of the card > × 2, + 1, cut, × 0.5: get once
× 2, + 1, cut, × 0.5 > Memory again: put once
::

You can see this effect on any laptop. NumPy works through the whole list for each step. If you go through it in small pieces, each piece stays in the fast memory of the processor:

```python
import numpy as np, time

x = np.random.default_rng(0).normal(size=40_000_000).astype(np.float32)

def separate(x):                          # every line walks through all numbers
    return np.maximum(x * 2.0 + 1.0, 0) * 0.5

def fused(x, n=16_384):                   # small pieces, all steps for each piece
    out = np.empty_like(x)
    for i in range(0, len(x), n):
        p = x[i:i + n] * 2.0
        p += 1.0
        np.maximum(p, 0, out=p)
        p *= 0.5
        out[i:i + n] = p
    return out

for f in (separate, fused):
    start = time.perf_counter()
    f(x)
    print(f.__name__, round(1000 * (time.perf_counter() - start)), "ms")
```

On our laptop: 88 ms and 38 ms. The same calculation, 2.3 times faster.

## Three kinds of fusion in an LLM
**1. A chain of small steps.** The switch in the [feed-forward part](feed-forward.html) calculates silu(a) × b. Separately: get a, put silu(a), get it again, get b, put the result. Fused: get a and b, put the result.

::bars Megabytes moved for the switch of one block (2,000 tokens, Llama 3.1 8B)
Two kernels | 287 MB | 287 | hot
One fused kernel | 172 MB | 172 | good
::

**2. The same input for several tables.** Query, key and value all start from the same vector x. Instead of three multiplications with three tables you glue the tables together and multiply once.

::matrix Three tables become one wide table
[x]
1, 2, 1
op ×
[Wq, Wk, Wv side by side]
1:cool, 0:cool, 2:ok, 1:ok, 0:warm, 1:warm
0:cool, 1:cool, 1:ok, 0:ok, 1:warm, 1:warm
1:cool, 1:cool, 0:ok, 1:ok, 2:warm, 0:warm
op =
[q, k, v at once]
2:cool, 3:cool, 4:ok, 2:ok, 4:warm, 3:warm
note: One trip for x and one start of a kernel instead of three. In the code of vLLM this layer is called QKVParallelLinear.
::

**3. A whole part as one hand-written kernel.** Attention is six steps: multiply, divide, mask, softmax, dropout, multiply. [FlashAttention](flash-attention.html) is one single kernel for all of them, and it never writes the huge table in the middle to the memory.

## Every start costs time too
The processor of the computer must start each kernel on the card. In normal PyTorch this takes several microseconds. That sounds like nothing. But one token of a model with 32 blocks needs about 1,000 small operations:

::bars One token for one user, if a start costs 5 microseconds (example)
The real work on the card | 4.8 ms | 4.8 | good
1,000 starts | 5.0 ms | 5 | hot
200 starts after fusion | 1.0 ms | 1 | warm
Recorded program, 1 start | 0.1 ms | 0.1
::

The card would wait for the processor half of the time. So fusion helps twice: fewer trips **and** fewer starts. The last line is a trick from the next lesson: [record the whole program](compilers.html) and start it with one command.

::stack What a fast engine fuses in one block of a Llama model
cols: Small operations | Fused into | What is saved
{tcp} 3 multiplications for q, k, v | 1 multiplication | 2 starts, 2 trips of x
{hot} multiply, scale, mask, softmax, multiply | FlashAttention | the whole table of scores
{good} 2 multiplications for the feed-forward part (gate and up) | 1 multiplication | 1 start, 1 trip of x
{good} silu, multiply | 1 kernel | 40% of the bytes
{warm} square, mean, root, divide, scale (the norm) | 1 kernel | 4 trips
::

## The classic: melting one layer into another
In interviews "layer fusion" often means an older trick from image models: **Conv + BN + ReLU**. A convolution (or any linear layer) calculates w × x + b. A batch norm follows: subtract the mean, divide by the spread. After the training both are fixed numbers. So you can calculate them into the weights once, and the second layer **disappears**.

::note Two layers become one (with one number each)
layer 1: y = 2 × x + 1 || weights: w = 2, b = 1
layer 2: z = (y − 3) / 2 || the norm: mean 3, spread 2
put in: z = (2 × x + 1 − 3) / 2 || only fixed numbers, except x
new layer: z = 1 × x − 1 || w = 1, b = −1. Exactly the same result
::

That does **not** work with the [RMS norm](residuals-and-norms.html) of an LLM. It divides by a number that is calculated new for each token. So in LLMs you fuse kernels, but you do not melt the norm into the weights. What you can melt: a finished [LoRA](lora.html) change into the weights.

## When is fusion not possible?
- The result in the middle is needed by somebody else too, for example by the [residual](residuals-and-norms.html) way. Then it must be written anyway.
- The cards must talk to each other in between ([parallel serving](parallel-serving.html)).
- The step needs **all** values first. A sum over everything ends the chain.

And big matrix multiplications hardly win anything from it: they calculate so much per byte that the trip does not matter.

> tip: Say it like this in an interview|"Fusion combines several operators into one kernel. The gain is not fewer FLOPs. It is fewer reads and writes to HBM and fewer kernel launches. In LLMs the important cases are merged QKV and gate/up projections, fused elementwise chains, and FlashAttention. The classic conv plus batch norm folding is different: there a layer is really removed because its constants are fixed."

## The official words
| They say | It means |
| **Kernel launch overhead** | The time it takes only to start a program on the card |
| **Vertical fusion, horizontal fusion** | Steps after each other become one, or equal steps side by side |
| **Loop fusion** | Two runs over the same numbers become one |

!! Fusion puts several operations into one kernel: fewer trips to the memory, fewer starts, the same result.
!! In LLMs: q, k and v in one multiplication, gate and up in one, activation chains, and FlashAttention for the whole attention.
!! Conv + BN folding calculates fixed numbers of one layer into the weights of the layer before.

?? What does fusion save, if the number of calculations stays the same?
Reads and writes to the memory of the card, and starts of kernels.
?? Why can q, k and v be calculated in one step?
They have the same input x. You put the three tables side by side.
?? Layer 1: y = 4x + 2. Layer 2: z = (y − 2) / 4. What is the fused layer?
z = x. The weight is 1 and the bias 0.
?? Why can the RMS norm not be melted into the weights?
Its divisor depends on the current token. It is not a fixed number.
?? Why do small operations win more from fusion than big matrix multiplications?
They calculate little per byte, so the trips to the memory take nearly all of the time.
