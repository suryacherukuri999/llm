title: GPU: what a graphics card does
sum: Thousands of small calculators and very fast memory on one board. Three numbers describe a card, and with them you can estimate nearly everything about inference.
words: gpu cpu graphics card h100 hbm vram bandwidth flops teraflops cuda tensor core pcie nvlink accelerator tpu memory speed hardware sram
---
A language model is a long list of multiplications and additions. For one token of a 70B model it is about 140 billion of them. A normal processor (**CPU**) would need seconds. A graphics card (**GPU**) needs milliseconds. This page explains why, and which three numbers you must know about a card.

> ex: One professor or ten thousand pupils|The professor solves the hardest exercise, one after the other. Ten thousand pupils cannot do that, but each of them can do 7 × 8. If you have ten million small multiplications, you go to the pupils. A CPU is the professor, a GPU is the school.

## Few strong cores, or thousands of simple ones
::stack Two kinds of processors
cols: | CPU | GPU (H100)
{plain} Calculating units | about 50 to 250 strong cores | 16,896 small cores and 528 units only for matrices
{plain} Good at | Different things one after the other, with many "if" | The same calculation for many numbers at once
{plain} Its memory | Large, but only some hundred GB per second | 80 GB, but 3,350 GB per second
{plain} In our story | Takes requests, cuts text into tokens, tells the GPU what to do | Does the calculating
::

A matrix multiplication fits perfectly: every cell of the result is its own small job, and no cell needs another cell.

::matrix Every cell of the result can be calculated by a different core
[A]
1, 2
3, 4
op ×
[B]
5, 6
7, 8
op =
[result]
19:cool, 22:warm
43:new, 50:ok
op at the same time
[who does it]
core 1:cool, core 2:warm
core 3:new, core 4:ok
::

## The parts of the machine
The card sits in a server next to the CPU. The important question is always: how fast can numbers move from one place to the next?

::flow Where the numbers live, and how fast they move (H100)
CPU:s@0,0 | Normal memory:db@0,1 | Disk:st@0,2
Card memory HBM:cache@1,1 | Cores:hl@2,1
Other cards:x@1,2 | Small memory in the chip:ok@2,0
CPU -- Normal memory
Normal memory > Card memory HBM: 64 GB/s
Disk > Normal memory
Card memory HBM => Cores: 3,350 GB/s
Card memory HBM <> Other cards: 450 GB/s
Cores <> Small memory in the chip
::

- **HBM** is the main memory of the card. The weights and the KV cache live here. It is stacked right beside the chip, so it is very fast.
- **The small memory inside the chip** (50 MB of shared cache on an H100) is faster still, but tiny. Every number must come here before a core can use it.
- **PCIe** is the road to the rest of the server: about 64 GB per second in each direction.
- **NVLink** is the fast road between cards: 450 GB per second in each direction on an H100.

::bars How long it takes to move the 141 GB of a 70B model
From a fast disk (10 GB/s) | 14 s | 14.1 | hot
From normal memory over PCIe | 2.2 s | 2.2
From card to card over NVLink | 0.31 s | 0.31
From HBM to the cores of one card | 0.042 s | 0.042 | good
::

## The three numbers of a card
::stack Learn these three. They decide everything later
cols: Number | It says | H100 | It limits
{tcp} Memory size | How much fits on the card | 80 GB | How large the model and how many chats
{hot} Memory speed (bandwidth) | How many bytes per second reach the cores | 3.35 TB/s | How fast words come out
{app} Calculating speed (FLOPS) | How many multiplications and additions per second | 989 TFLOPS in 16 bit | How fast the prompt is read
::

T stands for **tera**, a thousand billion. So 989 TFLOPS are 989,000 billion calculations each second.

## The surprise: the cores wait most of the time
Let one H100 write **one** token with an 8B model. Every weight must be fetched from memory once (16 GB), and used for two small calculations (16 billion FLOP).

::bars One token of an 8B model on an H100
Fetch the weights: 16 GB at 3.35 TB/s | 4.8 ms | 4.8 | hot
Calculate: 16 billion FLOP at 989 TFLOPS | 0.016 ms | 0.016 | good
::

Fetching takes about 300 times as long as calculating. So for a single user the card is a kitchen with 10,000 cooks and one door. If you remember one thing about inference, remember this. It has its own lesson: [the memory limit](memory-bound.html).

> warn: "GPU 100% busy" can lie|The well-known tool `nvidia-smi` shows only whether something was running. A card can show 100% while nearly all its cores are waiting for memory.

## How a program uses the card
The CPU is the boss. It sends small programs, called **kernels**, into a queue. The card runs one after the other and the CPU does not wait for each one.

::seq CPU and GPU work together
Program on the CPU | Card
0>1: load the weights || once, at the start
0>1: here are the tokens
0>1: run: attention of block 1
0>1: run: feed-forward of block 1
0: prepares the next request
1!: calculates block after block
1+>0: scores for the next token
::

In Python you see little of it. A library such as PyTorch sends the work. On cards from NVIDIA the language below is called **CUDA**.

## Not only one maker
::stack Chips for language models
cols: Maker | Chip | Note
{plain} NVIDIA | H100, H200, B200, Rubin | The most common. Most programs are written for it first
{plain} AMD | Instinct MI300X and later | A lot of memory on one card
{plain} Google | TPU | Used inside Google and rented in its cloud
{plain} Amazon | Trainium, Inferentia | Rented in its cloud
{plain} Apple | M chips | CPU and GPU share one memory, good for [your own laptop](on-device.html)
::

More about them, with numbers, in [hardware](hardware.html).

## The official words
| They say | It means |
| **VRAM** | The memory of a graphics card |
| **Tensor core** | The unit that only multiplies small tables |
| **TFLOPS (teraflops)** | Trillions of calculations per second |
| **SRAM** | The small and very quick memory inside the chip |
| **Accelerator** | General word for chips that are built for AI, also those that are no GPU |

!! A GPU does the same small calculation for thousands of numbers at once, and a matrix product is exactly that.
!! Three numbers describe a card: memory size, memory bandwidth, and FLOPS.
!! For a single request, writing tokens is limited by memory bandwidth, not by calculating power.

?? Why is a GPU better than a CPU for a matrix multiplication?
Every cell of the result is independent, so thousands of cores can work side by side.
?? What is HBM?
High bandwidth memory: the main memory of the card, stacked right beside the chip and very fast.
?? What is the difference between memory size and memory bandwidth?
Size says how much fits. Bandwidth says how many bytes per second can go to the cores.
?? How long does it take to read 16 GB at 3.35 TB per second?
16 / 3,350 seconds, about 4.8 milliseconds.
?? What is a kernel in this context?
A small program that runs on the graphics card, for example one matrix multiplication.
