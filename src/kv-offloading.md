title: KV offloading: a drawer, a cellar and a warehouse
sum: People think, read and drink coffee while their KV cache fills the most expensive memory in the house. How servers move it to normal memory, disks and other machines, and why fetching it back is quicker than calculating it again.
words: kv cache offloading cpu offload ssd nvme lmcache hicache mooncake store tiered cache multi-tier hierarchy remote kv store prefetch write back dynamo kvbm swap
---
The [prefix cache](prefix-caching.html) lies in the memory of the card. That is the fastest place, but also the smallest. In our example it holds 53 chats with 8,000 tokens each. A service has thousands of open chats. Most of them do nothing at the moment, because their person is reading. This page shows where else the cache can live.

> ex: Your desk|What you work on lies on the desk. What you need this week lies in the drawer. Old folders are in the cellar, and very old ones in a warehouse across town. You do not throw a folder away only because the desk is full. Going to the cellar is still quicker than writing everything again.

::cells A chat needs the card only now and then (one box = 10 seconds)
row Anna: writes:ok, reads:gap, reads:gap, types:gap, writes:ok, reads:gap, coffee:gap, coffee:gap, types:gap, writes:ok
row An agent: writes:ok, tool:gap, writes:ok, tool:gap, tool:gap, writes:ok, tool:gap, writes:ok, tool:gap, writes:ok
note: Green: the card works for this chat. The rest of the time its cache only lies there.
::

## Four floors
::stack Where a KV cache can live (sizes and speeds are typical for 2026)
cols: Floor | Size | Speed | Chats with 8,000 tokens (8B)
{hot} Memory of the card | 56 GB free | 3,350 GB/s | 53
{warm} Normal memory (RAM) | 1 TB | about 50 GB/s to the card | 950
{tcp} Fast disks (SSD) | 15 TB | about 10 GB/s | 14,000
{plain} Other machines | as much as you buy | 5 to 50 GB/s | everybody
::

Each floor is larger, cheaper and slower than the one above. Processors have worked like this for decades with their caches.

## Is fetching really quicker than calculating?
A chat with 8,000 tokens is 1.05 GB for our 8B model:

::bars Seconds until the old chat is ready again
From normal memory | 0.02 s | 0.02 | good
From a fast disk | 0.1 s | 0.105 | good
From another machine, 40 Gbit/s | 0.2 s | 0.21 | warm
Calculate again | 0.28 s | 0.277 | hot
::

You can find the border with one small calculation. Our card reads about 33,000 tokens per second, and each token makes 131,072 bytes. So calculating "produces" 4.3 GB of cache per second. Every storage that is **faster than 4.3 GB/s** wins. For a 70B model on four cards the border is almost the same (4.6 GB/s).

And there is a second point, even more important. While data is copied, the calculating units of the card are free. They can work for others.

> note: A border that moves|A quicker card reads faster, so the border goes up. A model with a [smaller cache](mqa-gqa-mla.html) moves it down. Always calculate with your own numbers.

## How it works
::flow The search goes from top to bottom
New message:c@0,0 | In the card?:p@1,0 | Go on at once:ok@2,0
In normal memory?:p@1,1 | Copy it up, 0.02 s:ok@2,1
On a disk or elsewhere?:p@1,2 | Copy it up, 0.1 s:s@2,2
Calculate:hl@1,3
New message > In the card?
In the card? > Go on at once: yes
In the card? > In normal memory?: no
In normal memory? > Copy it up, 0.02 s: yes
In normal memory? > On a disk or elsewhere?: no
On a disk or elsewhere? > Copy it up, 0.1 s: yes
On a disk or elsewhere? > Calculate: no
::

Often one text is found on two floors: the first blocks (the shared rules) are still in the card, the middle part comes from the memory, and the last sentence is new and must be calculated.

**Down**: finished blocks are copied to the next floor at once, in the background. When the card needs room, it can simply forget them, because a copy exists. **Up**: the copy starts while the request still waits in the line, so often nobody notices it.

::lanes Fetching while waiting
x: 0, 50 ms, 100 ms, 150 ms, 200 ms
lane Request :: 0-2 waits in the line:dim; 2-2.4 new:hot; 2.4-4 writes:ok
lane Copy from disk :: 0.2-1.9 8,000 old tokens:cool
::

Here is the idea with a card for 2 texts and a memory for 4:

```python
from collections import OrderedDict

class Tiers:
    def __init__(self, sizes):
        self.level = [OrderedDict() for _ in sizes]
        self.sizes = sizes

    def put(self, name, i=0):
        if i == len(self.sizes):
            return                                 # fell out at the bottom
        self.level[i][name] = True
        if len(self.level[i]) > self.sizes[i]:
            oldest, _ = self.level[i].popitem(last=False)
            self.put(oldest, i + 1)                # the oldest moves one floor down

    def get(self, name):
        for i, floor in enumerate(self.level):
            if name in floor:
                del floor[name]
                self.put(name)                     # used now, so back to the top
                return ["card", "memory", "disk"][i]
        self.put(name)
        return "calculate"

t = Tiers([2, 4])
print([t.get(x) for x in ["Anna", "Ben", "Cara", "Dev", "Anna", "Dev", "Ben"]])
# ['calculate', 'calculate', 'calculate', 'calculate', 'memory', 'card', 'memory']
```

## One warehouse for all servers
The memory of a machine belongs to its own server. But a store in the network can be shared by all:

::flow Any server can continue any chat
Router:lb@1,0
Server 1:s@0,1 | Server 2:s@1,1 | Server 3:s@2,1
Shared store for KV blocks:db@1,2
Router > Server 1
Router > Server 2
Router > Server 3
Server 1 <> Shared store for KV blocks
Server 2 <> Shared store for KV blocks
Server 3 <> Shared store for KV blocks
::

Now the [router](autoscaling-routing.html) is free. If the server that knows Anna is full, another one takes the chat and loads the blocks. A new server is useful from the first minute. DeepSeek reported in 2025 that 56% of all input tokens of its service came from a cache on disks.

::stack Tools with this job
cols: Tool | What it does
{good} vLLM, offloading connector | copies blocks to memory, files and object stores
{hot} SGLang HiCache | three floors: card, memory, shared store
{tcp} LMCache | a layer beside vLLM and SGLang that stores and shares KV blocks
{warm} Mooncake Store | the shared store behind Kimi, built from the memory of many machines
{app} NVIDIA Dynamo | a cache manager and router above several engines
::

## When is it worth it?
::cells Good and bad cases
row Much to win: long chats:ok, agents with tools:ok, same long documents:ok, big shared rules:ok
row Little to win: single questions:hot, short texts:hot, every text is new:hot
::

> warn: Do not forget|Cached texts are private data on a disk. They need encryption, an end date and a wall between customers. And after an update of the model all old blocks are worthless: the name of a block must contain the version of the model.

> tip: Say it like this in an interview|"KV offloading extends the prefix cache into CPU memory, SSD and a remote store. It pays off when the storage bandwidth is higher than prefill tokens per second times bytes per token, about 4 GB/s for an 8B model on an H100. Blocks are written back asynchronously and prefetched while the request is queued. It helps multi-turn chats and agents, and a shared store decouples routing from cache location."

## The official words
| They say | It means |
| **Memory hierarchy** | Fast and small at the top, slow and large at the bottom |
| **NVMe SSD** | The fast disk inside the server |
| **Host memory (DRAM)** | The normal memory of the server |
| **Tiered cache** | The cache lies in several kinds of memory |
| **KV Block Manager (KVBM)** | The part of NVIDIA Dynamo that moves the blocks |

!! Most open chats are idle. Their cache can move from the card to memory, disk or another machine.
!! Fetching wins if the storage is faster than about 4 to 5 GB per second. RAM and good disks are.
!! A shared store lets any server continue any chat.

?? Why not simply delete the cache of an idle chat?
At the next message everything must be read again. That costs time and blocks the calculating units.
?? A chat has 2 GB of cache. How long does it take from a disk with 10 GB/s?
0.2 seconds.
?? Why is copying better than calculating even if both took the same time?
During the copy the calculating units are free for others.
?? Why must the version of the model be part of the block name?
Another version has other weights, so its keys and values are different.
?? When does offloading bring nothing?
When texts are short or never come again.
