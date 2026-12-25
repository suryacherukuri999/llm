title: Distributed training: one model on thousands of cards
sum: One card would need 58 years for a model with 8 billion parameters. How a thousand cards share the work, how they agree on every step, and what happens when one of them breaks every few hours.
words: distributed training data parallelism ddp all-reduce ring all-reduce parameter server synchronous asynchronous straggler tensor parallelism pipeline parallelism bubble micro-batch gradient accumulation checkpointing fault tolerance mfu nccl linear scaling rule data parallel model parallel
---
Our [cost formula](data-and-scaling.html) says: Llama 3.1 8B needs about 507,000 hours on one H100. That is 58 years. Nobody waits that long, so the work is shared by many cards at the same time. This is called **distributed training**.

> ex: Many pupils, one answer sheet|A class shall improve one common text. Each pupil gets a copy and a different book. Everybody reads one page and writes down what should be changed in the text. Then they compare notes, take the average, and **all** make the same change in their copy. So all copies stay equal, and in one round the class has read thirty pages.

## The basic plan: data parallelism
Every card holds a full copy of the model and reads **different** texts. After the backward pass each card has its own [gradient](gradient-descent.html). They calculate the average, and every card makes the same step.

::flow One step with data parallelism
Texts A:c@0,0 | Card 1, copy of the model:s@1,0
Texts B:c@0,1 | Card 2, copy of the model:s@1,1 | Average of all gradients:hl@2,1 | Everybody makes the same step:ok@3,1
Texts C:c@0,2 | Card 3, copy of the model:s@1,2
Texts A > Card 1, copy of the model
Texts B > Card 2, copy of the model
Texts C > Card 3, copy of the model
Card 1, copy of the model > Average of all gradients
Card 2, copy of the model > Average of all gradients
Card 3, copy of the model > Average of all gradients
Average of all gradients > Everybody makes the same step
::

::matrix The gradients of two weights (small example)
[card 1]
3, −1
op and
[card 2]
5, 1
op and
[card 3]
1, −6
op →
[average]
3:ok, −2:ok
note: The result is the same as if one card had read all three texts.
::

More cards mean a larger batch, and the average of more texts is a steadier direction. So you may also take larger steps. With plain SGD the learning rate can grow as much as the batch, with Adam people often take the square root. In both cases a [warm-up](gradient-descent.html) comes first.

## How do thousands of cards calculate one average?
The first idea was a **parameter server**: all send their gradients to one machine, it calculates and sends the result back. With 8 cards and 16 GB of gradients, 128 GB arrive at this one machine. With 1,000 cards it drowns.

**Ring all-reduce** needs no centre. The cards sit in a circle and each talks only to its right neighbour. The gradient is cut into as many parts as there are cards:

::flow Everybody sends to the right at the same time, one part per round
Card 1:s@0,0 | Card 2:s@2,0
Card 4:s@0,1 | Card 3:s@2,1
Card 1 > Card 2: a part of the sum
Card 2 > Card 3: a part of the sum
Card 3 > Card 4: a part of the sum
Card 4 > Card 1: a part of the sum
::

::cells What each card holds after the two halves of the work (4 cards, 4 parts)
row Card 1, after 3 rounds: half done, ready:ok, half done, half done
row Card 2: half done, half done, ready:ok, half done
row Card 3: half done, half done, half done, ready:ok
row Card 4: ready:ok, half done, half done, half done
row All cards, after 6 rounds: ready:ok, ready:ok, ready:ok, ready:ok
note: First the sums grow while they travel. Then the finished parts travel once more around the circle.
::

```python
import numpy as np

N = 4
grads = [np.arange(1.0, 9.0) * (card + 1) for card in range(N)]
parts = [np.split(g.copy(), N) for g in grads]

for r in range(N - 1):                             # half 1: add up on the way
    moving = [parts[c][(c - r) % N].copy() for c in range(N)]
    for c in range(N):
        parts[(c + 1) % N][(c - r) % N] += moving[c]
for r in range(N - 1):                             # half 2: hand the sums around
    moving = [parts[c][(c + 1 - r) % N].copy() for c in range(N)]
    for c in range(N):
        parts[(c + 1) % N][(c + 1 - r) % N] = moving[c]

print(all((np.concatenate(p) == sum(grads)).all() for p in parts))    # True
```

The beauty: each card sends less than **twice** the size of the gradient, no matter how many cards there are.

::bars Data through the busiest machine, for 16 GB of gradients
Parameter server, 8 cards | 128 GB in | 128 | hot
Ring, 8 cards | 28 GB out | 28 | good
Ring, 1,024 cards | 32 GB out | 32 | good
::

Inside one server with NVLink those 28 GB need about 0.06 seconds. The calculation of a step takes some seconds, so the exchange hardly hurts.

## Wait for the slowest?
In **synchronous** training everybody waits until the average is ready. One slow card (a **straggler**) slows down all of them. In **asynchronous** training nobody waits, but then gradients arrive that were calculated with an old version of the weights, and the training can become unstable. LLMs are trained synchronously.

::lanes One hot card slows down everybody
x: 0, 1 s, 2 s, 3 s, 4 s
lane Card 1 :: 0-2 calculate:ok; 2-3 wait:dim; 3-3.5 average:cool
lane Card 2 :: 0-2 calculate:ok; 2-3 wait:dim; 3-3.5 average:cool
lane Card 3 :: 0-3 calculate, too hot:hot; 3-3.5 average:cool
::

## When the model does not fit
Data parallelism needs a full copy on every card. A large model does not fit, and in training it needs [eight times more memory](zero-fsdp.html) than in inference. Then the model itself is cut. You know the two ways from [serving](parallel-serving.html):

::stack Three ways to share the work
cols: Way | What is divided | What must be sent
{good} Data parallel | the texts | the gradients, once per step
{hot} Tensor parallel | every matrix | partial results, in **every block**: only inside one server
{warm} Pipeline parallel | the blocks: card 1 has 1 to 20, card 2 has 21 to 40 | the vectors at the borders
::

A pipeline has a problem: while card 1 works, the others wait. The cure is to cut the batch into small pieces, **micro-batches**, and to send them one after the other.

::lanes Four cards in a pipeline, first with one large piece
x: 0, 1, 2, 3, 4
lane Card 1 :: 0-1 all:ok
lane Card 2 :: 1-2 all:ok
lane Card 3 :: 2-3 all:ok
lane Card 4 :: 3-4 all:ok
::

::cells The same with four micro-batches: the empty corners are called the bubble
row Card 1: 1:ok, 2:ok, 3:ok, 4:ok, :dim, :dim, :dim
row Card 2: :dim, 1:ok, 2:ok, 3:ok, 4:ok, :dim, :dim
row Card 3: :dim, :dim, 1:ok, 2:ok, 3:ok, 4:ok, :dim
row Card 4: :dim, :dim, :dim, 1:ok, 2:ok, 3:ok, 4:ok
::

::bars Share of the time that cards stand still (4 cards in the pipeline)
1 piece | 75% | 75 | hot
4 pieces | 43% | 43 | warm
16 pieces | 16% | 16 | good
32 pieces | 9% | 9 | good
::

The formula: (cards − 1) ÷ (pieces + cards − 1). Real runs use all three ways together:

::steps How Meta placed Llama 3.1 405B on 16,384 cards
8 cards | tensor parallel, together in one server | every matrix in 8 parts
× 16 servers | pipeline parallel | one copy = 128 cards
× 128 copies | data parallel | 16,384 cards
::

## Something breaks every three hours
One card fails perhaps once in several years. With 16,384 of them that is daily business: in 54 days Meta counted 419 unplanned stops, one every 3.1 hours. Three of four came from the hardware. And because all cards wait for each other, one dead card stops everybody.

So the state of the training is saved again and again: a **checkpoint**, with the weights, the notes of the optimizer, the step number and the place in the data. How often? Saving costs time, but so does losing work:

::curve Lost time for each distance between two checkpoints (saving takes 1 minute, a stop every 3.1 hours)
x: minutes between two checkpoints
y: lost time in %
xr: 0, 120
yr: 0, 36
xt: 0=0, 19=19, 30=30, 60=60, 90=90, 120=120
yt: 0=0, 10=10, 20=20, 30=30
line lost [hot]: 5 21.3, 10 12.7, 15 10.7, 19 10.4, 30 11.4, 45 14.4, 60 17.8, 90 25.4, 120 33.2
mark 19 10.4 b: best: every 19 minutes
::

The best distance is √(2 × time to save × time between two failures). Here: √(2 × 1 min × 186 min) = 19 minutes. Two words for reports: **MFU** is the share of the top speed that the cards reach while they calculate (Meta: 38 to 43%). **Goodput** or effective time is the share of days with real progress (Meta: over 90%). The whole run as an interview question: [design the training of a large model](design-training.html).

> tip: Say it like this in an interview|"I start with data parallelism: every GPU has a copy, all-reduce averages the gradients. If the model with its optimizer state does not fit, I shard it with FSDP or ZeRO, or add tensor parallelism inside a node and pipeline parallelism across nodes, with micro-batches to shrink the bubble. At this scale failures are normal, so I plan checkpoints with the square root rule and spare nodes."

## The official words
| They say | It means |
| **Distributed data parallel (DDP)** | PyTorch's name for a full copy on each card |
| **NCCL** | NVIDIA's library for the talk between cards |
| **Gradient accumulation** | Add up several small batches, then make one step |
| **Linear scaling** | Twice the cards, twice the speed. In real life a bit less |
| **Fault tolerance** | The run goes on although a machine breaks |
| **Collective communication** | Talk in which all cards take part, such as all-reduce |

!! Data parallelism: equal copies, different texts, one averaged gradient, the same step everywhere.
!! In a ring all-reduce each card sends less than twice the size of the gradient, no matter how many cards there are.
!! At 16,000 cards something breaks every few hours. Checkpoints decide how much work is lost.

?? Why do all copies stay equal in data parallelism?
They start with the same weights and all make the same step with the same averaged gradient.
?? Why is tensor parallelism used only inside one server?
The cards exchange results in every block. Only the fast links inside a server are quick enough for that.
?? What is the bubble in a pipeline?
The time in which cards wait for their first piece or have finished their last one. More micro-batches make it smaller.
?? What is wrong with asynchronous training?
Gradients can come from old weights. That saves waiting time but makes the training of large models unstable.
?? How often should you save a checkpoint?
About every √(2 × time to save × time between two failures).
