title: Hardware: which chip is good at what?
sum: H100, B200, TPU, Groq, a Mac: how do you compare them? Three numbers are enough for the first answer: how much memory, how fast is it, how fast can it calculate. With examples from 2026.
words: gpu hardware h100 h200 b200 gb200 nvl72 rubin amd mi300x mi355x mi455x tpu trainium groq lpu cerebras sram hbm memory bandwidth flops nvlink apple silicon choosing hardware
---
In interviews you hear: "Which card would you take for this model?" Nobody expects a list of all chips. They want to see that you know **which number matters for which job**. You have already met all of them in [the lesson about graphics cards](gpu-basics.html). Now we use them.

> ex: Three questions about a kitchen|How many pots fit on the stove? (memory) How fast do the ingredients come from the store room? (memory speed) How fast can the cook cut? (calculating) A hotel with long menus needs a fast cook. A soup kitchen with one dish and 100 guests needs a fast store room.

::stack Three numbers, three questions
cols: Number | It decides | Rule
{plain} Memory in GB | does the model fit, how many users | weights + [KV cache](kv-cache-size.html) must fit
{hot} Memory speed in TB/s | writing (decode) | tokens per second for one user = speed ÷ size of the weights
{warm} Calculating in TFLOP/s | reading (prefill), training | tokens per second = half of the FLOP/s ÷ (2 × parameters)
{tcp} Link between cards in GB/s | [cutting a model](parallel-serving.html), [experts](moe-serving.html) | the more cards, the more important
::

## The chips of 2026
::bars Memory per chip in GB
NVIDIA H100 (2022) | 80 | 80 | cool
NVIDIA H200 (2024) | 141 | 141 | cool
NVIDIA B200 / GB200 (2025) | 186 | 186 | cool
AMD MI355X (2025) | 288 | 288 | good
Google TPU 8i (2026) | 288 | 288 | good
NVIDIA Rubin (2026) | 288 | 288 | cool
AMD MI455X (2026) | 432 | 432 | good
::

::bars Memory speed per chip in TB/s
NVIDIA H100 | 3.35 | 3.35 | hot
NVIDIA H200 | 4.8 | 4.8 | hot
NVIDIA B200 / GB200 | 8 | 8 | hot
AMD MI355X | 8 | 8 | hot
Google TPU 8i | 8.6 | 8.6 | hot
NVIDIA Rubin | about 20 | 20 | good
AMD MI455X | 23 | 23.3 | good
::

You see where the money goes: in four years the memory became 4 to 5 times as large and 6 to 7 times as fast, because inference asks for it.

What does it mean for one user? We take a 70B model with 8 bits (70.6 GB) and divide:

```python
chips = {"H100": (80, 3350), "H200": (141, 4800), "B200": (186, 8000),
         "Rubin": (288, 20000), "Mac with 128 GB": (128, 546), "PC memory": (256, 90)}

weights = 70.6                                       # GB: 70B parameters in 8 bits
for name, (size, speed) in chips.items():
    room = size - weights
    print(f"{name:16} {speed / weights:6.1f} tokens/s, {room:6.1f} GB left for caches")
# H100              47.5 tokens/s,    9.4 GB left for caches
# H200              68.0 tokens/s,   70.4 GB left for caches
# B200             113.3 tokens/s,  115.4 GB left for caches
# Rubin            283.3 tokens/s,  217.4 GB left for caches
# Mac with 128 GB    7.7 tokens/s,   57.4 GB left for caches
# PC memory          1.3 tokens/s,  185.4 GB left for caches
```

These are upper limits. Real servers reach 60 to 80% of them. (A real H100 would not do this job at all: with 9 GB nobody else fits in.)

## A completely different idea: memory inside the chip
A graphics card has its memory **beside** the calculating units. Some companies put it **inside**, as SRAM. That is much faster, but tiny:

::stack Beside or inside?
cols: Chip | Memory | Speed
{plain} NVIDIA B200 | 186 GB beside | 8 TB/s
{hot} Groq 3 LPU (NVIDIA, 2026) | 0.5 GB inside | 150 TB/s
{warm} Cerebras WSE-3, one chip as large as a plate | 44 GB inside | more than 20,000 TB/s
::

A 70B model does not fit into 0.5 GB. So you need a whole rack: 256 of these chips have 128 GB together. Each holds a small slice, and the token runs through all of them. The result is very fast writing for one user: from some hundred to more than 2,000 tokens per second for a model with 120 billion parameters (public tests, 2025 and 2026). The price is that few users fit in. In 2026 NVIDIA combines both: normal cards read and keep the KV cache, a rack of LPUs helps with the writing.

::cells Who is good at what?
row Reading long texts: GPU:ok, TPU:ok, LPU:gap, laptop:gap
row Many users at once: GPU:ok, TPU:ok, LPU:gap, laptop:gap
row Very fast for one user: GPU, TPU, LPU:ok, laptop:gap
row Private, at home: :gap, :gap, :gap, laptop:ok
::

## From chip to rack
::flow The farther away, the slower the link (speeds in one direction)
Chip and its memory, 8,000 GB/s:hl@0,0 | Machine: 8 cards, NVLink 900 GB/s:s@1,0
Hall: thousands of cards, network 50 to 100 GB/s:x@1,1 | Rack: 72 cards, NVLink 900 GB/s:s@0,1
Chip and its memory, 8,000 GB/s > Machine: 8 cards, NVLink 900 GB/s
Machine: 8 cards, NVLink 900 GB/s > Rack: 72 cards, NVLink 900 GB/s
Rack: 72 cards, NVLink 900 GB/s > Hall: thousands of cards, network 50 to 100 GB/s
::

That is why racks like the **NVL72** exist: 72 cards talk as if they were in one machine. For models with [experts](moe-serving.html) this is worth more than faster cards.

## Which one do you take?
::flow First the memory, then the speed
Weights + cache fit on one card?:p@0,0 | Take the cheapest one that fits:ok@1,0
Fit in 4 bits?:p@0,1 | Quantize, then one card:ok@1,1
Several cards with NVLink:s@0,2 | Very large MoE: a rack:hl@1,2
Weights + cache fit on one card? > Take the cheapest one that fits: yes
Weights + cache fit on one card? > Fit in 4 bits?: no
Fit in 4 bits? > Quantize, then one card: yes
Fit in 4 bits? > Several cards with NVLink: no
Several cards with NVLink > Very large MoE: a rack: not enough
::

And then compare the price for the **result**, not per hour. In October 2026 the middle public price was about 4.20 dollars per hour for an H100 and 8.20 for a B200. The second one costs twice as much, but its memory is 2.4 times as fast, and more users fit in. For the same text it is cheaper ([cost per token](cost-per-token.html)).

::stack Three names behind the hardware
cols: Name | What it is
{hot} CUDA | the programs of NVIDIA. Almost everything runs there first
{warm} ROCm | the same for AMD. vLLM and SGLang support it
{tcp} XLA, JAX | the compiler world of the Google TPUs
::

> note: Do not learn the table|These numbers are old in a year. Learn the three questions and one card by heart, for example the H100: 80 GB, 3.35 TB/s, about 1,000 TFLOP/s in BF16.

> tip: Say it like this in an interview|"I size memory first: weights plus KV cache for the target concurrency. Then I check decode, which is bandwidth divided by the bytes read per step, and prefill, which depends on FLOPS. If prompts are long, compute matters more; for chat, bandwidth. I compare dollars per million tokens at my latency target, not dollars per hour, and I check the software support before I choose something exotic."

## The official words
| They say | It means |
| **High-bandwidth memory (HBM)** | The fast memory directly beside the chip |
| **Application-specific chip (ASIC)** | Built for one kind of work only, such as Google's TPU |
| **Trainium** | Amazon's own chip for AI |
| **Thermal design power (TDP)** | How many watts a card may need under full load |

!! Memory size decides what fits, memory speed decides the writing, FLOP/s decide the reading.
!! Chips with SRAM inside are extremely fast for one user, but need hundreds of chips for one model.
!! Compare the price per token at your time limits, not the price per hour.

?? A model has 40 GB of weights, a card 8 TB/s. How fast can it write for one user at most?
8,000 ÷ 40 = 200 tokens per second.
?? Your service summarises long reports into one sentence. Which number of the card is important?
The calculating power, because nearly all work is reading.
?? Why can a Groq chip with 150 TB/s not simply replace a graphics card?
It has only 0.5 GB of memory. Hundreds of them are needed for one model.
?? What is special about an NVL72 rack?
72 cards are linked as fast as the cards in one machine.
?? Which two numbers of the H100 should you know?
80 GB of memory and 3.35 TB/s.
