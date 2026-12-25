title: GPU memory: what fills the card
sum: Weights, cache, working space and a safety gap. How a server divides the memory when it starts, why the card looks full without a single user, and what the typical errors mean.
words: gpu memory vram out of memory oom cuda out of memory error gpu_memory_utilization max_model_len max_num_seqs weights activations kv pool reserved nvidia-smi tensor parallel capacity planning fits how much gpu memory do i need gpu sharing mig multi-instance gpu mps time slicing
---
Will this model run on that card? This is the first question before every project. The answer is a bill with four lines.

> ex: Packing a camper van|The kitchen is built in and always takes the same space: these are the weights. The table must be free while you cook: that is the working space. What is left is for the luggage of the guests: the KV cache. More guests or bigger suitcases, and the van is full.

## Four things in the memory
::stack What needs memory during inference
cols: What | How big | When does it change?
{tcp} **Weights** | parameters × bytes per number | never, while the server runs
{good} **KV cache** | [bytes per token](kv-cache-size.html) × all tokens of all users | all the time
{warm} **Working space** | about 1 to 2 GB: the vectors on their way through the blocks, the scores, prepared programs | in every step
{plain} **Driver and safety gap** | a few hundred MB, and what you leave free | hardly
::

There are no gradients and no notes of an optimiser. Those exist only in [training](zero-fsdp.html), and that is why training needs several times more memory than inference.

## Will it fit? Six examples
::mem Llama 3.1 8B on three cards (GB)
unit: GB
max: 80
bar 24 GB card, BF16 :: 16.1 weights:cool; 5 cache:ok; 1 work:warm; 1.9 gap:gap
bar 24 GB card, 4 bits :: 4.9 weights:cool; 16.2 room for the cache:ok; 1 work:warm; 1.9 gap:gap
bar 80 GB card, BF16 :: 16.1 weights:cool; 56 room for the cache:ok; 1.5 work:warm; 6.4 gap:gap
::

On the small card with BF16 the model fits, but only about 38,000 tokens of cache. That is 4 users with 8,192 tokens. With [weights in 4 bits](quantization.html) it is 123,000 tokens, more than three times as many. So smaller weights do not only make room for a bigger model. They make room for **more users**.

::mem Llama 3.1 70B (GB)
unit: GB
max: 320
bar 1 × 80 GB, 4 bits :: 39.7 weights:cool; 32.4 cache:ok; 1.5 work:warm; 6.4 gap:gap
bar 2 × 80 GB, BF16 :: 141.1 weights:cool; 3.1 cache:hot; 3 work:warm; 12.8 gap:gap
bar 4 × 80 GB, BF16 :: 141.1 weights:cool; 147.3 room for the cache:ok; 6 work:warm; 25.6 gap:gap
::

Look at the middle line: a classic trap. "141 GB fits on two cards with 160 GB, great!" Yes, it starts. But only 3 GB are left for the cache, about 9,500 tokens. That is **one** user. "It fits" is not the same as "it can serve people".

## How a server divides the memory
You do not set the size of the cache. You tell the server how much of the card it may use, and it takes everything that is left:

::steps What vLLM does when it starts
Load the weights | from disk to the card | 16 GB, seconds to minutes
Try the worst case | one pass with the biggest allowed batch, to measure the working space | about 1.5 GB
Take the rest | everything up to the limit becomes the pool for the cache | 56 GB
Cut the pool into blocks | small pieces of 16 tokens each | [paged attention](paged-attention.html)
Prepare fast programs | recorded for typical batch sizes | then: ready
::

The limit is called `gpu_memory_utilization`. In vLLM the usual value was 0.92 at the end of 2026: 92 percent of the card.

> warn: The card looks full, and that is normal|You start the server, no user is there, and `nvidia-smi` shows 73 of 80 GB in use. Beginners think of a memory leak. But the pool is **reserved** at the start. To see how full it really is, look at the number that the server itself reports (in vLLM: `kv_cache_usage_perc`).

::lanes The memory of the card in the first minutes
x: start, 1 min, 2 min, 3 min, 4 min
lane nvidia-smi says :: 0-1 rising:warm; 1-4.6 73 GB:hot
lane Really used :: 0-1 weights; 1-2 16 GB; 2-3.3 16 + 4 GB:ok; 3.3-4.6 16 + 30 GB:ok
lane Users :: 1-2 nobody:dim; 2-3.3 15 users:ok; 3.3-4.6 115 users:ok
::

## Three errors and what they mean
::flow Read the error, then you know what is too big
Error at the start:c@0,1 | while loading the weights:hl@1,0 | no memory left for the cache:hl@1,1 | longest text does not fit:w@1,2
fewer bits or more cards:ok@2,0 | fewer bits, higher limit:ok@2,1 | lower max_model_len:ok@2,2
Error at the start > while loading the weights
Error at the start > no memory left for the cache
Error at the start > longest text does not fit
while loading the weights > fewer bits or more cards
no memory left for the cache > fewer bits, higher limit
longest text does not fit > lower max_model_len
::

1. **"CUDA out of memory" while loading.** The weights alone are too big. Use [fewer bits](choose-compression.html), or [spread the model](parallel-serving.html) over more cards.
2. **No memory left for the cache.** The weights fit, but nothing remains. The same cures, or raise the limit a little.
3. **The longest text does not fit.** The model allows 131,072 tokens, and one such text would need 17.2 GB. On a 24 GB card there are only 5 GB. So the server refuses to start. If your texts are never that long, say so: `max_model_len = 8192`.

And a fourth one, **in the middle of the work**: too many long texts at once. A good server does not crash. It throws one request out of the cache and calculates it again later. This is called [preemption](scheduling.html). Users notice it as a sudden pause.

## The four screws
::note Starting a server with vLLM
vllm serve meta-llama/Llama-3.1-8B-Instruct || the model
--gpu-memory-utilization 0.92 || higher: more room for users. Lower: space for other programs, more safety
--max-model-len 8192 || higher: longer texts are allowed. Lower: the server starts on a smaller card
--max-num-seqs 256 || the most users in one batch. Lower: less working space and shorter steps
--tensor-parallel-size 1 || the number of cards that share the model
::

```python
def plan(card_gb, cards, weights_gb, kv_per_token, tokens, work=1.5, use=0.92):
    pool = cards * (card_gb * use - work) - weights_gb
    if pool <= 0:
        return "does not fit"
    return f"{pool:.1f} GB for the cache, {pool * 1e9 / kv_per_token / tokens:.1f} users"

print(plan(24, 1, 16.06, 131_072, 8192, work=1))   # 5.0 GB for the cache, 4.7 users
print(plan(80, 1, 141.1, 327_680, 8192))           # does not fit
print(plan(80, 2, 141.1, 327_680, 8192))           # 3.1 GB for the cache, 1.2 users
print(plan(80, 4, 141.1, 327_680, 8192))           # 147.3 GB for the cache, 54.9 users
```

## A small model on a big card
For one language model you want the whole card, because every free gigabyte holds more users. But a [search model](vector-search.html) of 1 GB on an H100 wastes nearly everything. Then several programs can share the card:

::stack Three ways to share one card
cols: Way | How | Good to know
{plain} Time slices | the programs take turns | the memory is shared, and one greedy program slows down all others
{tcp} MPS | they calculate at the same time | the memory is shared too, and an error can hurt the neighbours
{good} MIG (multi-instance GPU) | the card is cut into up to 7 small ones | each has its own memory. An H100 gives 7 parts with 10 GB
::

> note: GB and GiB|A card "with 80 GB" shows about 81,500 MiB, which is 85 billion bytes. Tools count in steps of 1,024, brochures in steps of 1,000. We calculate with 80 billion bytes and are on the safe side.

> tip: Say it like this in an interview|"I take the memory of the card times 0.9, subtract the weights and one or two gigabytes of working space. The rest is the KV pool. I divide it by the bytes per token and get the number of tokens, and from that the number of users. If the pool is tiny, the model fits, but the service will not work."

## The official words
| They say | It means |
| **VRAM** | The memory of the card |
| **Out of memory (OOM)** | The room is not enough, and the program stops |
| **max_num_seqs** | vLLM's setting: the most requests in one step |
| **Activations** | Results in between, needed only for a moment |
| **Capacity planning** | Calculating beforehand how many cards and users are possible |

!! Memory of the card = weights + KV cache + working space + safety gap.
!! The server reserves the whole pool at the start, so the card looks full even without users.
!! "The weights fit" is not enough: what is left for the cache decides how many people you can serve.

?? Why does inference need much less memory than training?
There are no gradients, no optimiser and no saved vectors for the backward pass.
?? nvidia-smi shows 92% although nobody uses the server. Is that a leak?
No. The pool for the KV cache is reserved at the start.
?? The weights of a model take 141 GB, and you have two 80 GB cards. Good idea?
It starts, but only about 3 GB remain for the cache: enough for one user.
?? The server says that the longest text does not fit. What is the easiest cure?
Set a smaller max_model_len, if your texts are never that long.
?? Why do weights with fewer bits allow more users?
They leave more memory for the KV cache.
