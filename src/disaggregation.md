title: Disaggregation: some cards read, others write
sum: Reading and writing want different machines and different settings. Large services put them on separate cards and send the KV cache across. What must be sent, how long it takes, and when it is worth it.
words: disaggregated prefill decode disaggregation pd splitwise distserve mooncake dynamo llm-d kv transfer rdma nixl encode epd prefill decode ratio
---
[Prefill and decode](prefill-decode.html) are two very different jobs. [Chunked prefill](chunked-prefill.html) lets them live together in one card with small steps. The large services of today go further: they separate them. One group of cards only reads prompts. Another group only writes. This is called **disaggregation**, which just means "taking apart".

> ex: The restaurant kitchen|In a small kitchen one cook cuts vegetables and stands at the stove. In a large kitchen there is a cutting team and a stove team. Each has its own tools, and nobody runs back and forth. The price: the cut vegetables must be carried to the stove, quickly and without mistakes.

## The way of a request
::flow Reading here, writing there
User:c@0,0 | Router:lb@1,0 | Prefill cards:hl@2,0
Decode cards:ok@1,1 | KV cache:db@2,1
User > Router: question
Router > Prefill cards: 1. read
Prefill cards > KV cache
KV cache > Decode cards: 2. send
Decode cards > User: 3. write
::

::seq The same, step by step
Router | Prefill card | Decode card | User
0>1: question, 2,000 tokens
1!: reads all, first token
1=>2: KV cache, 262 MB
1+>3: first token
2: one step after the other
2+>3: next tokens
::

## Why separate?
::stack Two jobs, two wishes
cols: | Reading (prefill) | Writing (decode)
{hot} Limit | [the calculating units](gpu-basics.html) | the memory
{tcp} Group size | a few long prompts are enough | as many users as possible
{warm} Good card | much calculating power, memory less important | fast and large memory
{good} Goal | short [TTFT](latency-measures.html) | short, even TPOT
{plain} When to add cards | when prompts get longer | when answers get longer
::

If both sit on one card, you need one compromise for everything. When they are apart, a long prompt can never stop a writer, and each side gets its own number of cards, its own settings, even its own type of card.

## What must be carried across?
The KV cache of the whole prompt. Is that not too much? Let us calculate for Llama 3.1 8B (131,072 bytes per token) with a network card of 400 Gbit/s, so 50 GB per second:

::bars A prompt with 20,000 tokens
Reading it (half of top speed) | 0.82 s | 0.82 | warm
Sending 2.6 GB with 400 Gbit/s | 0.05 s | 0.052 | good
Sending with 10 Gbit/s, a normal network | 2.1 s | 2.1 | hot
::

With a fast network the sending costs 6% of the reading. With a normal one the idea is dead. That is why such systems use networks where one card writes directly into the memory of another (RDMA), without asking the processors. Models with [MLA](mqa-gqa-mla.html) have it easier: their cache is much smaller.

A trick hides even the rest. A block of the model is finished with its keys and values long before the last block is. So send each block as soon as it is ready:

::lanes Send while you still calculate (4 of the blocks)
x: 0, 0.2 s, 0.4 s, 0.6 s, 0.8 s, 1 s
lane Reading :: 0-1 block 1:warm; 1-2 block 2:warm; 2-3 block 3:warm; 3-4 block 4:warm
lane Sending :: 1-1.25 1:cool; 2-2.25 2:cool; 3-3.25 3:cool; 4-4.25 4:cool
lane Decode card :: 4.25-5 writes:ok
::

## How many cards for each side?
That depends only on the texts. Two services, both with 100 questions per second, and cards that read 33,000 tokens or write 7,900 tokens per second:

```python
from math import ceil

def cards(questions, tokens_in, tokens_out, read=33_000, write=7_900):
    return ceil(questions * tokens_in / read), ceil(questions * tokens_out / write)

print(cards(100, 2000, 300))     # summaries: (7, 4)
print(cards(100, 200, 1000))     # long answers: (1, 13)
```

::bars Cards for 100 questions per second
Summaries (2,000 in, 300 out): read | 7 | 7 | warm
Summaries: write | 4 | 4 | good
Long answers (200 in, 1,000 out): read | 1 | 1 | warm
Long answers: write | 13 | 13 | good
::

The mix changes during the day. So a planner moves cards from one side to the other.

## Does it pay?
The right measure is **goodput**: not all requests per second, but only those that were answered **within both time limits**.

::stack What was measured
cols: System | Result
{hot} DistServe (2024) | up to 7.4 times more requests within the same limits
{tcp} Splitwise (2023) | 1.4 times the throughput for 20% less money, with different cards for the two jobs
{good} DeepSeek (2025) | runs its own service like this: units of 4 machines read, units of 18 machines write
{warm} Mooncake (2024) | the service behind Kimi: 75% more requests
::

But these are the good cases. For a small service it is often a loss:

::flow Should you separate?
Long prompts and strict limits?:p@0,0 | Many cards, fast network?:p@1,0 | Separate them:ok@2,0
Chunked prefill is enough:s@0,1 | First add prefix caching and chunks:s@1,1
Long prompts and strict limits? > Many cards, fast network?: yes
Long prompts and strict limits? > Chunked prefill is enough: no
Many cards, fast network? > Separate them: yes
Many cards, fast network? > First add prefix caching and chunks: no
::

::stack The dark sides
cols: Problem | What happens
{hot} One side is idle | a card that only reads has nothing to do when nobody asks
{warm} More parts | a request now needs two healthy machines and a transfer
{tcp} Memory on both sides | the cache lies on the reading card until it was sent
{plain} Short prompts | the reading was only some milliseconds, nothing to win
::

The tools: vLLM and SGLang can play either role. A program above them distributes the work, for example **NVIDIA Dynamo** or **llm-d**. For models that also see pictures there is even a third group, which only turns pictures into vectors ([vision](vision.html)).

> tip: Say it like this in an interview|"Prefill is compute-bound and bursty, decode is memory-bound and steady. Colocated, they interfere and share one configuration. Disaggregation gives each its own pool, batch policy and hardware, and I scale them independently by TTFT and ITL. The cost is a KV transfer, which is small with RDMA and layer-wise streaming. I would do it at scale with long prompts, and use chunked prefill otherwise."

## The official words
| They say | It means |
| **P/D disaggregation** | The short name for this idea |
| **NIXL** | NVIDIA's library for moving the cache between machines |
| **P:D ratio** | Reading cards for each writing card |
| **EPD (encode, prefill, decode)** | Pictures get a group of cards too |

!! Separate cards for reading and writing: no more disturbance, and each side can be scaled alone.
!! The whole KV cache must travel. With a fast network that costs a few percent of the reading time.
!! It is for large services with long prompts. For small ones chunked prefill is simpler and cheaper.

?? What exactly is sent from the reading card to the writing card?
The keys and values of all prompt tokens in all blocks, and the first token.
?? The prompts of your users become twice as long. Which side needs more cards?
The reading side.
?? What is goodput?
The number of requests per second that were answered within the promised time limits.
?? Why send the cache block by block?
Sending overlaps with calculating, so almost no extra waiting time remains.
?? You have two cards and short questions. Do you separate reading and writing?
No. Each card would often be idle, and there is little to win.
