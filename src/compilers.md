title: Compilers and CUDA graphs: record the program once
sum: Python tells the card what to do, one small step at a time. A compiler reads the whole plan first and makes a better one. torch.compile, CUDA graphs, TensorRT-LLM and XLA without magic.
words: torch.compile dynamo inductor triton xla tensorrt tensorrt-llm onnx runtime graph compiler eager mode cuda graphs piecewise bucketing warmup cold start recompilation dynamic shapes kernel autotune
---
Normal PyTorch works like a person who reads a recipe line by line: read a line, do it, read the next one. That is easy to understand and to debug. It is called **eager mode**. But this person never sees that lines 3 to 7 could be done together. A **compiler** reads the whole recipe first and then writes a better one.

> ex: The route planner|A driver gets one address after the other by phone and drives back and forth through the town. A route planner gets all addresses in the morning, sorts them, and gives the driver one good round trip. The parcels are the same.

## From Python to a fast program
::flow What torch.compile does
Your Python code:c@0,0 | Graph of all steps:s@1,0 | Better graph:hl@2,0
Next runs are quick:c@0,1 | Fast, saved program:ok@1,1 | New kernels:s@2,1
Your Python code > Graph of all steps: watch it run
Graph of all steps > Better graph: fuse, reorder
Better graph > New kernels: for your card
New kernels > Fast, saved program
Fast, saved program > Next runs are quick
::

In PyTorch the part that watches your code is called **Dynamo**, and the part that writes the new kernels is called **Inductor**. Inductor writes them in a language named Triton. You need one line (with PyTorch):

```python
model = torch.compile(model)            # everything else stays the same
```

::steps What a compiler looks for
Useless work | results that nobody needs are not calculated | dead code
Fixed results | what is always the same is calculated once | constant folding
Fusion | several steps in one kernel | [the last lesson](fusion.html)
Memory plan | the same piece of memory is used again and again | fewer buffers
Choice of kernels | for each size it tries variants and takes the fastest | autotune
::

::cells The memory plan: five results, but only two places
row Without a plan: a:hot, b:hot, c:hot, d:hot, e:hot
row Place 1: a:ok, :gap, c:ok, :gap, e:ok
row Place 2: :gap, b:ok, :gap, d:ok, :gap
note: From left to right is time. As soon as nobody needs "a" any more, "c" takes its place.
::

How much does the choice of a kernel matter? The documentation of vLLM shows a real log for one matrix multiplication (8 × 2,048 times 2,048 × 3,072). The compiler tried a dozen variants:

::bars Milliseconds for the same multiplication
Best new kernel | 0.0130 | 0.013 | good
Standard library | 0.0160 | 0.016
A bad variant | 0.0215 | 0.0215 | hot
::

## Record once, play again: CUDA graphs
For every kernel the processor must send a command to the card. If the kernels are short, the card waits for the next command. A **CUDA graph** is a recording: you run the model once, the card notes all commands, and later one single command plays the whole list.

::lanes Sending commands one by one, or one recording
x: 0, 2 ms, 4 ms, 6 ms, 8 ms
lane Processor :: 0-4 command, command, command ...:hot
lane Card :: 0.5-4.3 work, wait, work, wait:warm
lane Processor again :: 0-0.5 play:ok
lane Card again :: 0.5-2.5 work without waiting:ok
::

The catch: a recording is fixed. The same sizes, the same places in memory. But a server has 3 users now and 11 users in the next step. So the server records several sizes and takes the next bigger one:

::cells 11 users, but only recordings for 1, 2, 4, 8, 16 and 32
row Recordings: 1, 2, 4, 8, 16:ok, 32
row The batch of 16: 11 users:ok, 5 empty:gap
note: Five places calculate nothing useful. That is cheaper than sending all commands again.
::

vLLM records only the parts **between** the attention steps, because attention has a different size for every text. These are **piecewise** recordings:

::arch One block in vLLM
Norm, q, k, v | ok | recorded and compiled
Attention | hl | runs freely: a new length in every step
Norm, feed-forward | ok | recorded and compiled
Next block | x | the same recording can be used again
::

All blocks in the middle of the model are equal. So the compiler needs only three different pieces: before the first attention, between two attentions, and after the last one.

## The price: a slow start
::lanes Starting a server
x: 0, 30 s, 60 s, 90 s, 120 s
lane First start :: 0-1 weights:cool; 1-2.6 compile:hot; 2.6-3.6 record:warm; 3.6-4.4 ready:ok
lane Second start :: 0-1 weights:cool; 1-1.6 cache:ok; 1.6-2.6 record:warm; 2.6-4.4 ready:ok
::

(The times are an example. They depend on the model and the disk.) The compiled kernels are saved in a folder. If you copy this folder to a new server, it starts much faster. This matters when you [add servers](autoscaling-routing.html) at a busy hour.

> warn: The slow surprise|If a size appears that the compiler has never seen, it may compile **again**, in the middle of the work. Users then wait for seconds. That is why servers run a warm-up with all typical sizes before they accept real requests.

## Which tools are there?
::stack From easy to fast
cols: Tool | What it is | For whom
{plain} PyTorch, eager | no compiler | experiments, debugging
{good} torch.compile | one line, works with most models | everybody. vLLM uses it inside
{tcp} XLA | the compiler of Google for TPUs, also behind JAX | TPUs, JAX
{hot} TensorRT-LLM | an engine of NVIDIA with hand-tuned kernels | only NVIDIA cards, highest speed
{plain} ONNX Runtime | runs one file format on many devices | small models, phones, processors
::

Do not expect wonders for a big LLM. The large multiplications are fast already, and [attention is a hand-written kernel](flash-attention.html). The compiler wins at the many small steps around them. The gain is large for small models and small batches, and small for large batches.

## The official words
| They say | It means |
| **Dynamic shapes** | The sizes change from request to request |
| **Recompilation** | A new size comes, and the compiler must work again |
| **Bucketing** | Round every size up to one of a few fixed sizes |
| **Cold start** | The first call is slow, because everything is still compiled |
| **Just-in-time compilation (JIT)** | Compile at the moment of the first call |

!! A compiler sees the whole plan, fuses steps, plans the memory and chooses the fastest kernels.
!! A CUDA graph is a recording of all commands: one start instead of a thousand. It works only for fixed sizes.
!! The price is a slow first start, so servers warm up and save the compiled programs.

?? What is the difference between eager mode and a compiled model?
Eager mode does one step after the other. A compiler first looks at all steps and writes a better program.
?? Why are CUDA graphs recorded for several batch sizes?
A recording has fixed sizes. The server takes the next bigger one and leaves some places empty.
?? Why does vLLM not record the attention?
Its size changes with the length of every text. The parts in between always have the same shape per token.
?? Your first request after a start takes 40 seconds. Why?
The model is compiled and recorded. Do a warm-up before the server gets real users.
?? When does compiling win only little?
With big batches of big models, because there the time is spent in large multiplications and attention.
