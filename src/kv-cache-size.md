title: How big is the KV cache? A formula to know by heart
sum: Five numbers from the model card, one multiplication, and you know how many users fit on a card. The most asked calculation in inference interviews, with real models.
words: kv cache size memory formula bytes per token calculate capacity concurrency gqa kv heads context length estimate interview math number of users gpu
---
The [KV cache](kv-cache.html) makes writing fast, but it eats memory. How much? You can calculate it in your head, and in an interview you will probably have to. The answer decides **how many people can use one card at the same time**.

> ex: Coats in a theatre|The theatre has 500 seats, but the cloakroom has only 200 hooks. In winter not the seats decide how many guests can come, but the hooks. For an LLM server the calculating units are the seats and the memory for the cache is the hooks.

## The formula
Each token leaves one key and one value, in every block, for every KV head.

::note Bytes for one token with Llama 3.1 8B
2 || a key and a value
× 32 || blocks
× 8 || KV heads. In the config file: num_key_value_heads
× 128 || numbers per head
× 2 || bytes per number (BF16)
= 131,072 bytes || per token, about 0.13 MB
::

Then multiply by the number of tokens and the number of users:

**cache = 2 × blocks × KV heads × head size × bytes × tokens × users**

All values stand in the file [config.json](inside-a-model-file.html) of the model. Attention: take the **KV heads** (8), not the normal heads (32). That is the most common mistake.

::bars What one user needs (Llama 3.1 8B)
One page of text, 650 tokens | 0.09 GB | 0.085 | good
A normal chat, 2,000 tokens | 0.26 GB | 0.262 | good
A long chat, 8,192 tokens | 1.07 GB | 1.074 | good
A long report, 32,768 tokens | 4.3 GB | 4.295 | warm
A book, 131,072 tokens | 17.2 GB | 17.18 | hot
::

## Different models, very different caches
::stack Bytes per token for real models (from their config files, BF16)
cols: Model | Blocks × KV heads × head size | Bytes per token
{good} Qwen2.5 7B | 28 × 4 × 128 | 57,344
{plain} Llama 3.1 8B | 32 × 8 × 128 | 131,072
{plain} Qwen3 32B | 64 × 8 × 128 | 262,144
{plain} Llama 3.1 70B | 80 × 8 × 128 | 327,680
{good} DeepSeek-V3, 671B | 61 blocks × 576 numbers (MLA) | 70,272
::

Two surprises. Qwen2.5 7B is nearly as big as Llama 8B, but its cache is less than half: it has only 4 KV heads. And the giant DeepSeek-V3 needs less per token than the small Llama, because it stores the keys and values in a compressed form called MLA. Without that trick it would need 4 MB per token, 57 times as much. [The lesson about MQA, GQA and MLA](mqa-gqa-mla.html) shows how this works.

## How many users fit?
First: what is free on the card? Llama 3.1 8B on an H100 with 80 GB:

::mem One H100 card with Llama 3.1 8B
unit: GB
max: 80
bar H100 :: 16.1 weights:cool; 56 room for the KV cache:ok; 1.5 work:warm; 6.4 kept free:gap
::

The server uses 92% of the memory (73.6 GB). 16.1 GB are weights and about 1.5 GB are working space. The rest, about 56 GB, is for the cache:

56,040,000,000 / 131,072 = **about 427,500 tokens**

That is one common pool. You can use it for a few long texts or for many short ones:

::curve Users at the same time on one H100 (8B model)
x: tokens per user (question and answer)
y: users
xlog
ylog
xr: 1000, 131072
yr: 2, 500
xt: 1000=1000, 4000=4000, 16000=16 000, 131072=131 072
yt: 3=3, 10=10, 50=50, 200=200
line users [hot]: 1000 427, 2000 214, 4000 107, 8192 52, 16384 26, 32768 13, 65536 6.5, 131072 3.3
mark 2000 214 ar: 214 with 2,000 tokens
mark 8192 52 ar: 52 with 8,192
mark 131072 3.3 al: 3
::

Double the length, and half of the users fit. vLLM prints this number at the start:

`GPU KV cache size: 427,536 tokens, Maximum concurrency for 131,072 tokens per request: 3.26x`

That does **not** mean that only three users fit. It is the worst case, in which everybody uses the longest text.

::mem The same pool of 427,500 tokens, used in three ways
unit: k tokens
max: 427.5
bar Only chats :: 427.5 214 users with 2,000 tokens each:ok
bar Only books :: 131 user 1:warm; 131 user 2:warm; 131 user 3:warm; 34.5 rest:gap
bar A mix :: 131 one book:warm; 296.5 148 chats with 2,000 tokens:ok
::

The server can mix long and short texts freely.

## Now the same for the big brother
Llama 3.1 70B with [FP8 weights](number-formats.html) on two H100 cards:

::mem Two H100 cards, together 160 GB
unit: GB
max: 160
bar 2 × H100 :: 70.6 weights in FP8:cool; 73.6 room for the KV cache:ok; 3 work:warm; 12.8 kept free:gap
::

73.6 GB / 327,680 bytes = 224,600 tokens: **27 users** with 8,192 tokens each. The card with the small model carried 52. A bigger model hurts twice: more weights and more cache per token.

## In Python
```python
def kv_bytes(layers, kv_heads, head, tokens=1, bytes_per_number=2):
    return 2 * layers * kv_heads * head * bytes_per_number * tokens

def users(card_gb, weights_gb, work_gb, per_token, tokens, use=0.92):
    free = card_gb * use - weights_gb - work_gb
    return free * 1e9 / (per_token * tokens)

small = kv_bytes(32, 8, 128)
large = kv_bytes(80, 8, 128)
print(small, large)                                   # 131072 327680
print(round(users(80, 16.06, 1.5, small, 8192), 1))   # 52.2
print(round(users(160, 70.6, 3, large, 8192), 1))     # 27.4
```

## Six ways to make it smaller
::stack Which factor of the formula do you attack?
cols: Factor | Trick
{good} KV heads | fewer of them: [GQA, MQA](mqa-gqa-mla.html). Decided when the model is built
{good} Head size | store a compressed form: MLA
{warm} Bytes per number | [cache in 8 or 4 bits](kv-compression.html)
{warm} Tokens | shorter prompts, a [sliding window](long-context.html), summaries of old text
{app} Users | [share equal beginnings](prefix-caching.html): one copy for all
{tcp} Place | [move sleeping chats](kv-offloading.html) to the normal memory of the computer
::

> tip: Say it like this in an interview|"Two times layers times KV heads times head dimension times bytes. For Llama 8B that is 131 kilobytes per token, so 8,000 tokens are about one gigabyte. On an 80 GB card about 56 GB are left after the weights, so about 50 long chats fit. Memory, not compute, limits the number of users."

## The official words
| They say | It means |
| **Capacity** | How many tokens, or users, fit |
| **num_key_value_heads, head_dim** | The names in the config file for two numbers of the formula |
| **Memory footprint** | The room that something needs |

!! Bytes per token = 2 × blocks × KV heads × head size × bytes per number. For Llama 3.1 8B: 131,072.
!! What is left after the weights is the pool for the cache, and it decides how many users fit.
!! The cache size does not follow the model size. Fewer KV heads or MLA can make a big model cheaper than a small one.

?? Which numbers do you need from the config file?
The number of blocks, the number of KV heads and the head size. Bytes per number is 2 for BF16.
?? A model has 40 blocks, 4 KV heads, head size 128, BF16. Bytes per token?
2 × 40 × 4 × 128 × 2 = 81,920.
?? 40 GB are free for the cache, a token needs 131,072 bytes. How many users with 4,000 tokens?
About 305,000 tokens, so 76 users.
?? Why is the log line "maximum concurrency 3.26x" not the real number of users?
It assumes that every user fills the longest possible text. Most texts are much shorter.
?? Why can a 671B model need less cache per token than an 8B model?
It stores keys and values in a compressed form (MLA).
