title: Prefix caching: read the same beginning once
sum: Most requests start with the same text: instructions, documents, the chat so far. Why the server can keep its keys and values, how it finds them again, and how one badly placed date ruins everything.
words: prefix caching prompt caching radixattention radix tree sglang hash chain system prompt cache hit eviction lru cache salt cached tokens discount kv reuse ttft
---
You send the tenth message in a chat. The app sends the **whole** chat again: the instructions, nine questions, nine answers, and your new sentence. Must the model read all of it again? No. The keys and values of the old part were calculated a minute ago. If the server kept them, only the new sentence is left. That is **prefix caching**.

> ex: Learning a play|An actor learned the first act yesterday. Today the second act is on the plan. Nobody learns the first act again, it is still in the head. But if one word at the very beginning changes the whole story, everything after it must be learned anew.

## Why only the beginning?
The keys and values of a token depend on the token itself, its position and **everything before it**. They do not depend on what comes later (remember the [causal mask](causal-mask.html)). So if two texts start in the same way, this part of the cache is the same, number by number. After the first difference nothing fits any more.

::cells Two requests to the same assistant (each box = one block of 16 tokens)
row Anna: rules:ok, rules:ok, rules:ok, menu:ok, menu:ok, Anna asks:cool, more:cool
row Ben: rules:ok, rules:ok, rules:ok, menu:ok, menu:ok, Ben asks:warm
note: The green blocks are calculated once and used by both.
::

## How does the server find it?
The cache already lies in [blocks](paged-attention.html). Each full block gets a name, a **hash**: a short number that is calculated from its content. The trick is what goes into the hash: the tokens of this block **and the hash of the block before**.

::flow A chain of names
Tokens 1 to 16:c@0,0 | Tokens 17 to 32:c@1,0 | Tokens 33 to 48:c@2,0
name a1:db@0,1 | name b7:db@1,1 | name c4:db@2,1
Tokens 1 to 16 > name a1
Tokens 17 to 32 > name b7
Tokens 33 to 48 > name c4
name a1 > name b7
name b7 > name c4
::

So one name stands for the whole text up to this point. The server looks up the names one after the other until one is missing:

```python
import hashlib

def names(tokens, size=4):                         # size 4 instead of 16, to see more
    out, before = [], ""
    for i in range(0, len(tokens) - size + 1, size):      # only full blocks
        block = before + "|".join(tokens[i:i + size])
        before = hashlib.sha256(block.encode()).hexdigest()[:4]
        out.append(before)
    return out

def hits(old, new):
    n = 0
    for a, b in zip(names(old), names(new)):
        if a != b:
            break
        n += 1
    return n

rules = "You are a kind waiter . Be short . Never talk about politics .".split()
anna = rules + "What is the soup today ?".split()
ben  = rules + "Do you have fish ?".split()
print(names(anna)[:4], hits(anna, ben))            # the first 3 blocks are equal
date = ["Friday"] + rules
print(hits(anna, date + "Do you have fish ?".split()))    # 0
```

SGLang calls its version **RadixAttention**. It keeps all texts in one tree. Every branch is a place where two texts begin to differ:

::tree What the server remembers
rules, 1,500 tokens*
  menu, 800*
    Anna's chat
    Ben's chat*
  weather tool, 300
    Cara's question
::

A new request walks down from the top as far as its text fits.

## What does it save?
A chat with 1,500 tokens of instructions, 100 per question and 300 per answer:

::bars Tokens to read in ten messages
Without prefix caching | 34,000 | 34000 | hot
With prefix caching | 2,500 | 2500 | good
::

::bars Waiting time for the first word at message ten (Llama 3.1 8B, H100)
Read all 5,200 tokens | 0.17 s | 0.172 | hot
Read only the 100 new ones | 0.005 s | 0.005 | good
::

With a model ten times as big the first number is almost 2 seconds. In real services the hit rate is high: DeepSeek reported in 2025 that 56% of all input tokens came from the cache. That is why companies sell such tokens so cheaply: in 2026 often for 5 to 10% of the normal input price.

## Put the stable things first
You decide how much is found again. Everything that changes belongs to the **end**:

::cells Bad: the clock stands at the top. Good: the clock stands at the end
row Bad: clock:hot, rules:hot, rules:hot, menu:hot, question:hot
row Good: rules:ok, rules:ok, menu:ok, clock:hot, question:hot
note: Red blocks must be calculated for every request.
::

::stack What breaks the chain?
cols: Mistake | Better
{hot} Date, time or a request number at the top | put it at the end, or leave it out
{hot} User name in the first sentence | after the shared rules
{hot} JSON with keys in changing order | always sort the keys
{warm} Tools added or removed in the middle of a chat | keep the list fixed
{warm} Cutting off the oldest messages each time | cut seldom, but a big piece
{warm} Another [LoRA adapter](many-loras.html) | has its own cache, nothing is shared
::

## When the memory is full
Finished blocks are not deleted. They stay as long as nobody needs the room. Then the server removes the block that was not used for the longest time (**LRU**, least recently used), and among those of one text the **last** one first, because a later block is worthless without the earlier ones. Blocks that a running request uses are never removed.

::cells Which block goes first?
row Block: rules:ok, menu:ok, Cara 1:warm, Cara 2:warm, Cara 3:hot
row Used by: 14 now, 9 now, nobody, nobody, nobody
row Last used: now, now, 4 min ago, 4 min ago, 4 min ago
note: First "Cara 3", then "Cara 2", then "Cara 1".
::

Instead of deleting, blocks can move to [normal memory or disk](kv-offloading.html).

## Two things to know with many users
**Several servers.** The cache lies on one card. If your next message goes to another server, it is lost. So the [router](autoscaling-routing.html) should send a chat to the server that knows it.

::flow Send people where their text already is
Anna, message 10:c@0,0 | Router:lb@1,0 | Server 1, knows Anna's chat:ok@2,0
Server 2, knows nothing:s@2,1
Anna, message 10 > Router
Router > Server 1, knows Anna's chat: 100 tokens to read
Router ~> Server 2, knows nothing: 5,200 tokens
::

**Secrets.** A hit is faster, and time can be measured. So a stranger could test whether somebody else has sent a certain text. If that matters, give every customer a secret extra word in the hash. In vLLM it is called `cache_salt`.

> tip: Say it like this in an interview|"KV values depend only on the preceding tokens, so requests with the same prefix can share them. Each full block is hashed together with its parent's hash; a lookup walks the chain until the first miss. It cuts TTFT and prefill compute, not decode. It works best when the static part comes first and when the router is cache-aware. I would watch the hit rate as a key metric."

## The official words
| They say | It means |
| **Radix tree** | The form in which SGLang keeps all beginnings: a tree with shared parts |
| **Eviction** | The memory is full, so the block that was unused for longest goes |
| **Cached input tokens** | Tokens that were found in the cache. Providers charge less for them |
| **System prompt** | The fixed rules at the beginning of every request |

!! Equal beginning, equal cache: the server reads only what is new.
!! The name of a block contains the name of the block before, so one name stands for the whole text up to there.
!! Put fixed things first and changing things last. One date at the top destroys every hit.

?? Why can two texts with the same end not share their cache?
Keys and values contain information about everything before. A different beginning changes them all.
?? Which waiting time gets shorter, TTFT or TPOT?
TTFT, because only reading is saved.
?? A prompt starts with the current second. What is the hit rate?
0%, because the first block is different every time.
?? Why are only full blocks stored?
Each name belongs to exactly 16 fixed tokens. A half block can still change.
?? Why does the router matter?
The cache lies on one server. On another one everything must be read again.
