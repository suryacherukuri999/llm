title: PagedAttention: memory in small pieces
sum: Nobody knows how long an answer will be. Old servers reserved memory for the longest case and wasted more than half of it. The idea that made vLLM famous comes from operating systems: small blocks and a table.
words: pagedattention paged attention vllm kv cache blocks block table fragmentation reservation internal external copy on write virtual memory paging block manager block size 16
---
[Continuous batching](batching.html) fills the places, but each user needs memory for the [KV cache](kv-cache-size.html), and it grows with every token. How much memory do you give to a new user? You do not know if the answer will have 5 or 5,000 tokens. This page explains the famous answer.

> ex: Tables in a restaurant|A cautious waiter keeps a table for twelve free for every guest, "perhaps friends will come". After five guests the restaurant is full, with five people in it. A better waiter has small tables. Every guest gets one, and another one is added when friends really come. They need not stand side by side: the waiter has a list.

## The old way: one long piece
Until 2023 the cache of a user had to lie in **one** piece, as long as the longest answer that was allowed:

::mem The memory of an old server, measured in places for 100 tokens
unit: places
max: 15
bar Reserved :: 6 for Anna:ok; 6 for Ben:cool; 3 hole:gap
bar Really used :: 2 Anna:ok; 4 empty:gap; 2 Ben:cool; 4 empty:gap; 3 hole:gap
::

Cara would need 6 places in one piece, but only 3 are free. So Cara must wait, although only 4 of 15 places are really used.

::stack Three kinds of waste
cols: Name | What it is | In the restaurant
{hot} Reserved | free now, will be used later | chairs for friends who come at eight
{warm} Inside | reserved, but never used | chairs for friends who never come
{tcp} Outside | holes between the pieces, too small for anybody | two chairs here, one there
::

The builders of vLLM measured the systems of that time:

::bars How much of the cache memory was wasted? (vLLM, 2023)
Older servers, bad case | 80% | 80 | hot
Older servers, good case | 60% | 60 | warm
With PagedAttention | under 4% | 4 | good
::

## The new way: small blocks and a table
Operating systems solved the same problem in the 1960s. A program sees one long memory. In reality it is cut into pages that lie anywhere, and a table says where.

**PagedAttention** does this with the cache. The free memory is cut into equal **blocks**, each for 16 tokens. Every request has a **block table**:

::cells Two requests in the same memory (every number is one block)
row Table of A: 0→7:ok, 1→2:ok, 2→5:ok
row Table of B: 0→4:cool, 1→1:cool
row Memory: :gap, B1:cool, A1:ok, :gap, B0:cool, A2:ok, :gap, A0:ok, :gap, :gap
row Block no.: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
note: The third block of A (its number 2) lies in place 5. The order in the memory does not matter.
::

::mem One H100 with Llama 3.1 8B: 56 GB for the cache
unit: GB
max: 80
bar Card :: 16 weights:cool; 56 about 26,700 blocks of 2.1 MB:ok; 8 other:dim
::

With 427,500 tokens this memory has room for 26,700 blocks. Each request takes only what it needs **now**.

## What happens while writing?
::batch Anna's request: a new block every 16 tokens
cols: 14, 15, 16, 17, 18, ..., 32, 33
x: tokens of the text
row Block 7: A, A, A, A, A, A, A, A
row Block 2: ., ., ., A, A, A, A, A
row Block 5: ., ., ., ., ., ., ., A
say: d=belongs to Anna
mark 4: token 17: one more block
mark 8: token 33: one more
::

The waste is now only in the last block: at most 15 of 16 places. Let us build it:

```python
class BlockPool:
    def __init__(self, n):
        self.free = list(range(n))                 # numbers of free blocks
        self.table = {}                            # request -> its blocks
        self.length = {}                           # request -> its tokens

    def add_tokens(self, who, n):
        blocks = self.table.setdefault(who, [])
        need = -(-(self.length.get(who, 0) + n) // 16) - len(blocks)   # round up
        if need > len(self.free):
            return False                           # no room: somebody must wait
        blocks += [self.free.pop() for _ in range(need)]
        self.length[who] = self.length.get(who, 0) + n
        return True

    def finish(self, who):
        self.free += self.table.pop(who)
        del self.length[who]

pool = BlockPool(6)
print(pool.add_tokens("Anna", 40), pool.table)     # True {'Anna': [5, 4, 3]}
print(pool.add_tokens("Ben", 30), pool.free)       # True [0]
print(pool.add_tokens("Cara", 20))                 # False: needs 2 blocks, 1 is free
pool.finish("Anna")
print(pool.add_tokens("Cara", 20), pool.table["Cara"])       # True [3, 4]
```

::flow The life of a block
Free:ok@0,0 | In use by one request:hl@1,0 | In use by several:s@2,0
Kept as a memory:db@1,1
Free > In use by one request: a text grows
In use by one request > In use by several: same beginning
In use by one request > Kept as a memory: request finished
Kept as a memory > Free: room is needed
::

## A present on top: sharing
Two tables may point to the **same** block. If you ask for three different answers to one question, the question is stored only once:

::cells Three answers to one long question
row Answer 1: Q:warm, Q:warm, Q:warm, a:ok, a:ok
row Answer 2: Q:warm, Q:warm, Q:warm, b:cool
row Answer 3: Q:warm, Q:warm, Q:warm, c:new, c:new
row In memory: Q:warm, Q:warm, Q:warm, a:ok, a:ok, b:cool, c:new, c:new
note: 8 blocks instead of 14. Each block counts how many tables point to it. It is free only when the count is 0.
::

If one answer wants to change a shared block that is not full yet, it gets its own copy first. This is called **copy on write**, again an old trick of operating systems. The same sharing between different users is [prefix caching](prefix-caching.html).

## What does it cost?
- The attention program must jump from block to block. That needs a special kernel and a little time.
- The size of the block is a choice. Small blocks waste less, large ones are quicker to read and need smaller tables. vLLM takes 16 tokens.
- Nothing is reserved. So it can happen that all blocks are used while everybody still writes. Then the [scheduler](scheduling.html) must throw somebody out for a moment.

> note: Two different things|PagedAttention does not make the cache smaller and does not change the attention formula. It only stores the same numbers without holes. Making them smaller is another page: [compression](kv-compression.html).

> tip: Say it like this in an interview|"Output length is unknown, so contiguous allocation reserves the maximum and wastes 60 to 80% of the KV memory. PagedAttention splits the cache into fixed-size blocks and maps logical to physical blocks with a table per sequence, as in virtual memory. Waste is limited to the last block, and blocks can be shared with reference counts and copy on write. More sequences fit, so the batch and the throughput grow, 2 to 4 times in the paper."

## The official words
| They say | It means |
| **Internal fragmentation** | Reserved room that nobody uses |
| **External fragmentation** | Free gaps between the pieces, each one too small |
| **Block manager** | The part that gives out blocks and takes them back |

!! Old servers reserved one long piece per request and wasted 60 to 80% of the memory.
!! PagedAttention cuts the memory into blocks of 16 tokens. A table says where they lie, and a new one is added only when it is needed.
!! Several requests can point to the same block. So equal beginnings are stored once.

?? A text has 50 tokens. How many blocks of 16 does it need, and how many places stay empty?
4 blocks with 64 places, so 14 stay empty.
?? Why can the blocks lie anywhere?
The block table says for each part of the text where its block is.
?? Where does the idea come from?
From the virtual memory of operating systems: pages and a page table.
?? When is a shared block free again?
When no table points to it any more, so when its counter is 0.
?? Does PagedAttention make one single user faster?
Hardly. It lets more users fit in, so the whole card gives more.
