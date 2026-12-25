title: Multi-LoRA: one model, a thousand small add-ons
sum: Every customer wants their own version of the model. A thousand full models would need a thousand cards. With LoRA adapters they share one, even in the same batch. How that works and what it costs.
words: multi-lora serving lora adapter punica s-lora max_loras max_lora_rank adapter swapping merge weights fine-tuned model customers tenants one base model
---
A law firm trained the model on its letters, a hospital on its reports, a shop on its products. Each of them has a [fine-tuned](fine-tuning.html) version. If you serve every version as a full model, each needs 16 GB and its own card, and most cards wait for work. There is a much cheaper way, because the versions are almost the same.

> ex: One actor, many costumes|A small theatre does not hire a new actor for every role. One actor changes the coat and the hat. The actor is expensive, the hats are cheap, and a thousand of them fit into one cupboard.

## What an adapter is
[LoRA](lora.html) does not change the big weights at all. It adds two thin matrices, A and B, next to them. Only these are trained. For one customer they make up a tiny file:

::bars Size for Llama 3.1 8B
The base model | 16,060 MB | 16060 | hot
Adapter, rank 16, all matrices | 84 MB | 84 | good
Adapter, rank 16, only attention | 27 MB | 27 | good
::

::flow Every matrix gets a small side road
x:c@0,0 | big matrix W, for everybody:s@1,0 | add:hl@2,0 | y:ok@3,0
A, down to 16 numbers:w@1,1 | B, up again:w@2,1
x > big matrix W, for everybody
big matrix W, for everybody > add
x > A, down to 16 numbers
A, down to 16 numbers > B, up again
B, up again > add
add > y
::

## Two ways to serve it
You can **merge**: calculate W + A × B once and store the result as a normal model. Or you keep the side road **separate** and choose it for each request.

::stack Merge or keep separate?
cols: | Merged | Separate
{good} Speed | like a normal model | a few percent slower
{hot} Memory | 16 GB per customer | 16 GB once + 84 MB per customer
{tcp} Good for | one customer with much traffic | many customers with little traffic
{warm} Change of customer | load another model | choose another small file
::

::bars Memory for 100 customers
Merged: 100 full models | 1,606 GB | 1606 | hot
Separate: one base + 100 adapters | 24 GB | 24.4 | good
::

1,606 GB are at least 21 H100 cards only for the weights. 24 GB fit on one, with much room for the [KV cache](kv-cache-size.html).

## Different customers in one batch
Now the best part. The big matrix is the same for all, so all tokens go through it **together**, as in any [batch](batching.html). Only the side road is different:

::cells One step with four users and two adapters
row User: Anna:cool, Ben:warm, Cara:cool, Dev
row Big matrix: together:ok, together:ok, together:ok, together:ok
row Side road: law:cool, hospital:warm, law:cool, none:gap
row Result: y:ok, y:ok, y:ok, y:ok
note: Anna and Cara both work for the law firm. Dev uses the model without an adapter.
::

```python
import numpy as np

rng = np.random.default_rng(0)
d, r = 64, 4
W = rng.normal(size=(d, d))                                      # one big matrix
adapters = {name: (rng.normal(size=(d, r)), rng.normal(size=(r, d)))
            for name in ("law", "hospital")}

def step(X, who):
    Y = X @ W                                                    # all users together
    for name, (A, B) in adapters.items():
        rows = [i for i, w in enumerate(who) if w == name]       # users of this adapter
        Y[rows] += X[rows] @ A @ B                               # the small side road
    return Y

X = rng.normal(size=(4, d))
Y = step(X, ["law", "hospital", "law", None])
A, B = adapters["hospital"]
print(np.allclose(Y[1], X[1] @ (W + A @ B)))                     # True: same as merged
print(W.size, A.size + B.size)                                   # 4096 512
```

The papers **Punica** and **S-LoRA** (both 2023) showed how to do this quickly for many adapters. Punica needed only about 2 ms more per token. S-LoRA served thousands of adapters from one card.

## Where do a thousand adapters live?
Not all in the card. Again there are [floors](kv-offloading.html):

::flow An adapter comes when it is needed
Card: the 8 busiest:hl@0,0 | Memory: 200 more:db@1,0 | Disk: all 5,000:st@2,0
Memory: 200 more > Card: the 8 busiest: 2 ms
Disk: all 5,000 > Memory: 200 more: 10 ms
::

The times are for a file of 84 MB. The scheduler tries to put requests with the same adapter close together, so it does not have to change the "hats" all the time.

## How you use it
Adapters look like models. The name in the request decides:

::note vLLM with two adapters
vllm serve meta-llama/Llama-3.1-8B-Instruct || the base model, loaded once
--enable-lora || allow side roads
--lora-modules law=/ad/law hospital=/ad/hosp || name = folder of the adapter
--max-loras 8 || how many different adapters may be in one step
--max-lora-rank 16 || the largest rank. Do not set it higher than needed, it costs memory
--max-cpu-loras 200 || how many wait in the normal memory
::

::seq A request for the law firm
App | Router | vLLM
0>1: model = "law", question
1>2: to a server that has "law" ready
2: adapter in the card? if not, load it
2: joins the running batch
2+>0: answer
::

## The limits
::stack When it does not work
cols: Limit | Why
{hot} Another base model | an adapter fits only to the model it was trained on
{warm} Very large changes | a new language or very new abilities may need [full training](fine-tuning.html)
{tcp} Many different adapters in every step | small irregular calculations, the step gets slower
{plain} Sharing the [prefix cache](prefix-caching.html) | not possible between adapters: their keys and values are different
::

> warn: Load only what you trust|vLLM can load new adapters while it runs. Its documentation warns that this is a security risk and should be used only in a closed, trusted environment.

> tip: Say it like this in an interview|"With multi-LoRA serving one base model stays in GPU memory and each request selects a low-rank adapter. The base matmul is batched for everyone; the adapter part is computed per group and added. Adapters are megabytes, so they are cached in GPU, CPU and disk tiers with LRU. I merge the adapter only if one tenant has enough traffic to fill its own GPU."

## The official words
| They say | It means |
| **max_loras, max_lora_rank** | vLLM's settings: adapters per batch, and their largest rank |
| **Adapter swapping** | An adapter comes to the card when somebody needs it |
| **Multi-tenant** | Many customers share the same machines |

!! An adapter is a small file (about 30 to 100 MB for an 8B model), the base model is shared by all.
!! Users with different adapters can be in the same batch: the big part together, the small part separately.
!! Merge only for a customer who fills a card alone.

?? 50 customers, one base model with 16 GB, adapters with 84 MB. How much memory do the weights need?
16 GB + 4.2 GB = about 20 GB.
?? What is calculated together in a batch with different adapters?
The multiplication with the big shared matrices.
?? When is merging better?
When one customer has so much traffic that a card works only for them.
?? Why can two customers with different adapters not share the prefix cache?
The adapters change the keys and values, so the same text gives different numbers.
?? How does a client choose the adapter?
With the name in the field "model" of the request.
