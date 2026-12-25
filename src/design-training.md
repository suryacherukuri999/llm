title: Design the training of a large model
sum: Thirty billion parameters, two thousand cards, one month, four million dollars. How to share the work, which talk goes over which wire, and how a run survives a broken machine every single day.
words: design distributed llm training system design interview 30b model cluster tensor parallel pipeline parallel data parallel checkpoint recovery fault tolerance spare nodes straggler hang data loader deterministic resume mfu cost asynchronous checkpoint scheduler infiniband
---
The other design questions are about answering. This one is about **making** a model. It is asked for jobs near training, and it is a good test of everything you know about [many cards](many-gpus.html). The short version of the task: "Train a model with 30 billion parameters on 10 trillion tokens. You have 2,048 H100."

> ex: A relay run around the world|256 teams run together, day and night, for a month. If one runner falls, all must stop, because they hold one rope. So there are spare runners at the road, and every ten minutes somebody writes down exactly where they are. After a fall they go back to the last note, not to the start.

## 1. What should it do?
::stack Agree on this first
cols: What | How well
{plain} One model, all the texts, once | the plan was chosen with [small test runs](data-and-scaling.html) before
{plain} Go on by itself after a failure | within 15 minutes, also at 3 at night
{plain} Lose no text and read none twice | also after a restart
{plain} Show the health of the run | loss, speed, slow machines, money
::

Leave out: collecting the texts, and the [later training](rlhf-dpo.html) to an assistant.

## 2. How big is it?
::note The estimate
6 × 30 billion × 10 trillion || 1.8 × 10²⁴ FLOP for the whole run
÷ (2,048 cards × 989 T × 40%) || 25.7 days of pure calculating
÷ 0.9 || 28.6 days, because one tenth gets lost with failures and repairs
× 2,048 × 24 h × 3 dollars || about 4.2 million dollars
One minute of standing still || 100 dollars
::

(989 T = 989 trillion FLOP per second, the top speed of an H100. Real runs reach about 40% of it.)

## 3. How do we cut the model?
In training each parameter needs about [16 bytes](zero-fsdp.html): the weight, its gradient, the exact original and two notes of the optimizer. That makes 480 GB. In addition come the results that wait for the way back. How many cards for one copy?

::mem What lies on each card (GB)
unit: GB
max: 90
line 80: one H100
bar One copy on 8 cards :: 60 model and notes:hot; 26 waiting results:hot
bar One copy on 16 cards :: 30 model and notes:ok; 13 waiting results:warm; 37 free:gap
::

So one copy lies on two servers with 8 cards each:

::steps From one card to 2,048
8 cards in one server | every matrix is cut in 8 parts | tensor parallel
× 2 servers | blocks 1 to 30 here, 31 to 60 there | pipeline
× 128 copies | each reads other texts | data parallel
= 2,048 cards | in 256 servers
::

Why exactly this way? Because the three kinds of talk are very different, and so are the wires:

::stack Which talk goes over which wire?
cols: Talk | How often | Wire
{hot} Between the 8 parts of a matrix | in every block | NVLink inside the server, 450 GB per second
{warm} From server 1 to server 2 | once per piece of text | network, 50 GB per second: put both under the same switch
{good} Average of all 128 copies | once per step, 7.5 GB per card | network through the whole hall, 0.15 seconds, while the cards calculate
::

One step: 1,024 texts with 8,192 tokens each, 8 texts for each copy. A step takes about 1.9 seconds, and the whole run needs 1.2 million steps.

> note: Another good answer|With [ZeRO](zero-fsdp.html) the notes of the optimizer are spread over all copies. Then even 8 cards per copy are enough, and there is no pipeline. Say both, and say that you would measure both for one hour.

## 4. The drawing
::flow The controller watches, the servers calculate
Job file:c@0,0 | Controller:hl@1,0 | 4 spare servers:x@2,0
Texts as numbers:st@0,1 | 256 servers:s@1,1 | Checkpoints:db@2,1
Screens and alarms:ok@1,2
Job file > Controller
4 spare servers > Controller
Controller > 256 servers: start, stop
Texts as numbers > 256 servers
256 servers > Checkpoints: every 10 minutes
256 servers > Screens and alarms: speed, loss
::

The **job file** contains everything that decides the result: code version, sizes, learning rate, list of texts, the random seed. Without it nobody can repeat the run.

### The texts must be countable
If a server breaks at step 101, the new one must read **exactly** the texts of step 101. So nobody asks a queue for "the next text". The number of the step alone says which texts come:

```python
import random

def shuffled(n, seed):                     # same seed, same order, on every machine
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order

ORDER = shuffled(1_000_000, seed=7)

def texts_for(step, copy, copies=128, per_copy=8):
    start = (step * copies + copy) * per_copy
    return ORDER[start:start + per_copy]

before = [texts_for(step, copy=3) for step in (100, 101, 102)]
# the server of copy 3 breaks, a spare one takes its place and starts at step 101
after = [texts_for(step, copy=3) for step in (101, 102)]
print(before[1:] == after)                 # True

one_step = [t for copy in range(128) for t in texts_for(100, copy)]
print(len(one_step), len(set(one_step)))   # 1024 1024     no text twice
```

## 5. A machine breaks every day
Meta saw a stop every 3.1 hours with 16,384 cards. With 2,048 cards that is about one per **day**, 28 in the whole run. Nobody gets up at night for that. The controller does it:

::lanes One failure, about 14 minutes and 1,400 dollars
x: 0, 2 min, 4 min, 6 min, 8 min, 10 min, 12 min, 14 min
lane Controller :: 0-1 notice:hot; 1-2.5 stop all, take a spare:warm; 2.5-4.5 load checkpoint:warm
lane Servers :: 0-4.5 stand still:dim; 4.5-7 repeat lost steps:cool
mark 7: as far as before
::

::stack Not every failure looks like one
cols: What happens | How you see it | What you do
{hot} A program crashes | it ends with an error | restart with a spare server
{hot} A card hangs | no error, but no step for 5 minutes | a **watchdog** stops everything and restarts
{warm} One card is slow | all steps get longer, this card always comes last | swap the server at the next stop
{warm} The loss jumps up | a peak in the curve | go back some hours, skip these texts or use smaller steps
::

The third one is mean. Nothing is broken, but all 2,048 cards wait for the slowest one.

## 6. Checkpoints
::note What must be saved, 12 bytes per parameter = 360 GB
exact weights, 4 bytes each || the FP32 originals, not the rounded ones
two notes of Adam, 8 bytes || without them the first steps after a restart are wrong
step number and learning rate || also tells which texts come next
states of the random numbers || so that the run is the same as without a failure
::

Writing 360 GB takes a minute or more. If all cards wait for that, you will save rarely, and each failure costs a lot. The trick: copy the numbers quickly into the normal memory of the server (22.5 GB per card, about half a second), calculate on, and write to the store **in the background**:

::bars Time lost with saving and with repeating (calculated, a stop every 24.7 h)
Every hour, all wait 1 minute | 3.7% | 3.7 | hot
Every 10 minutes, in the background | 0.5% | 0.5 | good
::

3.2% of 4.2 million dollars are 134,000 dollars, for some lines of code. A checkpoint counts only when **all** parts are written and checked. Keep the last three, and one per day for the case that the loss goes wrong.

## 7. What changes the bill?
::bars Millions of dollars for the run
Plan: 40% of top speed, 90% real progress | 4.2 | 4.21
Only 35% of top speed | 4.8 | 4.81 | hot
Only 80% real progress | 4.7 | 4.74 | hot
45% of top speed | 3.7 | 3.74 | good
::

Twice as many cards cost about the same and finish in half of the time, as long as the speed per card does not fall. The best money is spent before: some days of small runs that show that the plan works.

> tip: Say it like this in an interview|"Compute is six times parameters times tokens, 1.8e24 FLOP, so about 29 days on 2,048 H100s at 40% MFU and 90% goodput. State is 16 bytes per parameter, 480 GB, so a replica needs two nodes: TP 8 inside the node over NVLink, PP 2 across nodes, 128 data-parallel replicas. I expect a failure per day, so a controller with watchdogs, hot spares, deterministic data loading and asynchronous sharded checkpoints every ten minutes keeps the loss under one percent."

## The official words
| They say | It means |
| **Fault tolerance** | The run goes on although a machine breaks |
| **Straggler** | One slow card that all others must wait for |
| **MFU (model FLOPs utilization)** | The share of the top speed that is really used, here 40% |
| **InfiniBand** | A very fast network between servers |
| **Mean time between failures (MTBF)** | Here about 25 hours |

!! Three numbers start the design: 6 × parameters × tokens, 16 bytes per parameter, and one failure per day.
!! Cut where the wire is fast: matrices inside a server, blocks between two neighbours, copies across the hall.
!! The order of the texts, the checkpoint and the spare servers together make a failure cheap.

?? Why does one copy of the model not fit on 8 cards here?
Model and notes need 60 GB per card, and the waiting results about 26 GB more. A card has only 80 GB.
?? Why should the step number alone decide which texts are read?
After a restart the new server knows exactly where to go on. No text is lost and none is read twice.
?? What is a hang, and how do you find it?
A card stops working without an error. A watchdog notices that no step was finished for some minutes.
?? Why are the notes of the optimizer part of the checkpoint?
Adam uses the average of earlier gradients. Without it the first steps after a restart go in a wrong direction.
?? You double the number of cards. What happens to the price?
It stays about the same, because the run takes half of the time, if the speed per card does not fall.
