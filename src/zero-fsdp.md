title: ZeRO and FSDP: when training needs too much memory
sum: A model that answers happily on one card needs eight times more memory while it learns. Where the 16 bytes per number come from, and three clever ways to make them fit.
words: zero redundancy optimizer deepspeed fsdp fully sharded data parallel fully_shard mixed precision master weights loss scaling activation checkpointing gradient checkpointing optimizer state offload memory training oom shard
---
You can chat with an 8B model on one H100 and fill only a fifth of its memory. Start a full training of the same model on the same card, and it stops before the first step: out of memory. Why? And how do people train models that are a hundred times larger?

> ex: Cooking or writing the recipe|To cook you need the recipe. To **improve** a recipe you need much more on the table: the clean original, a working copy, a list of changes, and notes on what you have already tried. The table is suddenly full, although the recipe did not get longer.

## Sixteen bytes per parameter
In inference a weight in BF16 needs 2 bytes. In training there are five things on the table **for every weight**:

::stack What lies on the card for each parameter
cols: What | Format | Bytes
{tcp} The weight for calculating | BF16 | 2
{warm} Its gradient | BF16 | 2
{app} The exact original of the weight | FP32 | 4
{hot} Adam's note 1: average gradient | FP32 | 4
{hot} Adam's note 2: average square | FP32 | 4
::

::bars Memory for a full training, before the first text comes in
One H100 has | 80 GB | 80 | good
8B model: 8 billion × 16 bytes | 128 GB | 128 | warm
70B model | 1,129 GB | 1129 | hot
::

### Why keep an exact original?
[BF16](number-formats.html) is quick, but near 1.0 its next larger number is 1.0078. One training step changes a weight by much less than that. So the change would be rounded away, every time:

```python
import numpy as np

def bf16(x):                              # round to the nearest BF16 number
    bits = np.array([x], dtype=np.float32).view(np.uint32)
    return ((bits + 0x8000) >> 16 << 16).astype(np.uint32).view(np.float32)[0]

exact, rough = np.float32(1.0), np.float32(1.0)
for _ in range(1000):                     # a thousand tiny steps
    exact += np.float32(0.001)
    rough = bf16(rough + np.float32(0.001))
print(round(float(exact), 3), rough)      # 2.0 1.0
```

::snap A step of 0.001 disappears in BF16
range: 0.98, 1.02
levels: 0.984, 0.988, 0.992, 0.996, 1, 1.0078, 1.0156
x: 1.001:hot
top: 1.0 + 0.001
low: BF16 numbers
::

After a thousand steps the exact weight has doubled, the rough one has not moved. So the calculating is done in BF16, but the small changes are collected in FP32. This is **mixed precision** training.

## And the results of the way there
The [backward pass](gradient-descent.html) needs the results of the forward pass again. For one token that is about 84,000 numbers per block in Llama 3.1 8B. For **one** text of 8,192 tokens:

::bars Saved results for one row of 8,192 tokens (8B model, our estimate)
Keep everything | 44 GB | 44 | hot
Keep only the entrance of each block | 3.5 GB | 3.5 | good
::

The second line is **activation checkpointing**. You keep only the vector at the entrance of each block (2.1 GB) and throw the rest away. On the way back you calculate each block once more from its entrance, so all results are needed for only one block at a time (1.4 GB):

::cells Four blocks on the way back
row Normal: all results 1:hot, all results 2:hot, all results 3:hot, all results 4:hot
row Checkpointing: entrance 1:ok, entrance 2:ok, entrance 3:ok, block 4 again:warm
::

The price is one more forward pass. Instead of 1 (there) + 2 (back) = 3 units of work you do 4: a third more computing for a twentieth of this memory. Nearly every large training does this.

## The waste in data parallelism
In [data parallelism](many-gpus.html) every card has a full copy of everything. Eight cards hold eight times the same notes of the optimizer. But the notes are needed for only one moment, when the step is made. In 2019 Microsoft had the idea to remove this waste: **ZeRO**, the zero redundancy optimizer. It has three stages.

::cells Stage 1: every card keeps the notes for only a part of the weights (4 cards)
row Card 1: weights:cool, gradients:warm, notes 1:hot
row Card 2: weights:cool, gradients:warm, notes 2:hot
row Card 3: weights:cool, gradients:warm, notes 3:hot
row Card 4: weights:cool, gradients:warm, notes 4:hot
note: "Notes" here means the exact original and the two notes of Adam: 12 of the 16 bytes.
::

Each card makes the step for **its** part of the weights and sends the new weights to the others. Stage 2 also divides the gradients. Stage 3 divides the weights too:

::cells Stage 3: no card has a whole model any more
row Card 1: weights 1:cool, gradients 1:warm, notes 1:hot
row Card 2: weights 2:cool, gradients 2:warm, notes 2:hot
row Card 3: weights 3:cool, gradients 3:warm, notes 3:hot
row Card 4: weights 4:cool, gradients 4:warm, notes 4:hot
::

::bars Memory per card for the 8B model on 8 cards (without the saved results)
Normal copies | 128 GB | 128 | hot
Stage 1 | 44 GB | 44 | warm
Stage 2 | 30 GB | 30 | good
Stage 3 | 16 GB | 16 | good
::

But a card cannot calculate block 5 with an eighth of its weights. In stage 3 the cards fetch them from each other, just for the moment of use:

::seq One block in stage 3
Card 1 | The other cards
0>1: my part of block 5
1>0: your parts of block 5
0+: calculates block 5 with its own texts
0: throws the foreign parts away
0>1: my part of block 6
1>0: your parts of block 6
::

Good programs fetch block 6 while block 5 is still calculating, so that nobody waits. The traffic grows to about 1.5 times that of normal data parallelism.

## FSDP: the same idea inside PyTorch
**FSDP** (fully sharded data parallel) is PyTorch's own version of stage 3. A **shard** is one of the parts. In the new form it is one function (with PyTorch, started with `torchrun --nproc_per_node 8 train.py`):

```python
import torch
from torch.distributed.fsdp import fully_shard

for block in model.layers:            # every block is fetched and dropped as a unit
    fully_shard(block)
fully_shard(model)                    # and what is left: embeddings, last layer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)   # after the sharding!

loss = model(tokens).loss             # the training loop stays as it was
loss.backward()
optimizer.step()
```

## Which tool when?
::stack From small to large
cols: Situation | Take
{good} Fine-tune a model on one card | [LoRA or QLoRA](lora.html): train only a small extra part
{good} Everything fits on each card | normal data parallelism
{tcp} The notes do not fit | ZeRO stage 1 or 2: hardly any extra traffic
{warm} The model does not fit either | FSDP or ZeRO stage 3, with activation checkpointing
{hot} Hundreds of billions of parameters | also cut the matrices and the blocks: [tensor and pipeline parallel](many-gpus.html)
{plain} No cards left | offload: put notes into normal memory. Works, but is slow
::

> tip: Say it like this in an interview|"Mixed-precision training with Adam needs 16 bytes per parameter: BF16 weight and gradient, FP32 master weight, and two FP32 moments. ZeRO removes the redundancy of data parallelism: stage 1 shards the optimizer state, stage 2 also the gradients, stage 3 also the weights, which are all-gathered block by block. FSDP is stage 3 in PyTorch. Activation checkpointing saves activations for about a third more compute."

## The official words
| They say | It means |
| **Out of memory (OOM)** | The card is full, and the program stops |
| **Loss scaling** | With FP16: multiply the loss, so that small gradients do not become 0 |

!! Full training with Adam: 16 bytes per parameter. 8B parameters are 128 GB, before the first text comes in.
!! ZeRO and FSDP divide what every copy would hold twice: first the notes, then the gradients, then the weights.
!! Activation checkpointing: forget the results, calculate them again on the way back. A third more work, a small part of the memory.

?? Where do the 16 bytes come from?
2 for the weight in BF16, 2 for the gradient, 4 for the exact weight in FP32, and 4 + 4 for the two notes of Adam.
?? Why is a FP32 original needed?
The steps are so small that BF16 would round them away. The weight would never change.
?? What does ZeRO stage 3 cost?
More traffic: the weights of each block must be fetched before use, about 1.5 times the traffic of normal data parallelism.
?? When is activation checkpointing useful?
When the saved results of long texts fill the memory. You pay with one extra forward pass.
?? What is the difference between ZeRO and FSDP?
The idea is the same. ZeRO comes from Microsoft's DeepSpeed and has three stages, FSDP is built into PyTorch and corresponds to stage 3.
