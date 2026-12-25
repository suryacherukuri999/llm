title: Explain it out loud: the transformer and the KV cache
sum: The two questions that come in nearly every interview about LLMs. A plan for any explanation, two complete two-minute texts with the drawing for the board, and how to practise them.
words: explain transformer two minutes 2 minutes explain kv cache interview answer whiteboard elevator pitch how to explain communication practice speaking follow-up questions what happens when you press enter
---
You have read about a hundred pages. In the interview you get two minutes and a white board. Knowing something and **saying** it are two different skills, and the second one needs practice too. This page gives you texts that you can say out loud, and the pictures that you draw meanwhile.

> ex: The way to the station|You know your town very well, and a visitor asks for the station. If you name every street, they are lost. You say: "Over the bridge, along the river, then you see the big clock." If they want to know more, they ask. An explanation in an interview is the way to the station, not the whole town.

## A plan that fits every question
::steps Five parts, always in this order
What is it? | one sentence, without any technical word | 10 s
Which problem does it solve? | what was slow or impossible before | 20 s
How does it work? | three steps, and you draw them | 60 s
What does it cost? | one number of a real model | 20 s
What follows from it? | the door to the next question | 10 s
::

Then stop and ask: "Shall I go deeper into one of these parts?" The last part is a small trick. The next question usually grows out of your last sentence. So end with something that you know well.

::stack The same knowledge, said in two ways
cols: Weak | Strong
{plain} starts with "Q times K transposed" | starts with "each word collects information from the words before it"
{plain} five minutes without a break | two minutes, then a question back
{plain} "the cache makes it much faster" | "for 1,000 tokens about 500 times less work"
{plain} guesses when they do not know | "I do not know that number, but I can estimate it"
::

## The transformer
First the short form. Say it if you are asked in passing:

> tip: 30 seconds|"A transformer reads a text as a row of vectors, one for each token, and guesses the next token. It is a stack of equal blocks. In each block, attention lets every token collect information from the tokens before it. Then a small network works on each token alone. At the end, the last vector is compared with all tokens of the vocabulary, and one of them is chosen. It is added to the text, and everything starts again."

Now the long form, with the board:

::steps Two minutes about the transformer (on the right: the time, and what you draw)
What is it? | "It is a network that reads a text and guesses the next token. Nearly all language models of today are built this way." | 0:00 the words
Which problem? | "Before 2017, networks read word by word and kept everything in one memory of fixed size. They forgot the beginning, and the work could not be split. A transformer sees all words at once." | 0:10 no drawing
How: the start | "The text is cut into tokens. Each token becomes a vector, here 4,096 numbers. The position is added by turning the vectors." | 0:30 small columns
How: attention | "Then come 32 equal blocks. First attention: each token makes a query, a key and a value. The query is compared with the keys of all earlier tokens. Softmax makes shares out of the scores, and the token takes this mix of the values. So 'is' learns from 'France'. Several heads look for different things." | 0:45 the block
How: feed-forward | "Then a small network works on each token alone. Here are 70% of the weights. Around both parts runs a shortcut: the result is added to the input, so nothing is lost." | 1:15 the plus signs
How: the end | "The last vector is compared with 128,000 tokens. Each gets a chance, one is chosen and added to the text, and the next round begins." | 1:35 the arrow back
Cost, and what follows | "Every token looks at all earlier ones, and each new token needs a whole pass. That is why we need the KV cache." | 1:50 a circle around it
::

::arch What stands on your board at the end (Llama 3.1 8B)
The capital of France is | c | 5 tokens
Embedding | s | 4,096 numbers for each token
Attention | hl | who tells me something?
+ | add
Feed-forward | st | think alone, 70% of the weights
+ | add
Compare with 128,000 tokens | q | a chance for each
Paris | ok | append it, start again
skip 3-4
skip 5-6
frame 3-6: × 32 blocks
::

::flow Three questions that come next, with the shortest answer
Transformer:hl@0,1
Why divide by √d?:c@1,0 | Why many heads?:c@1,1 | How does it know the order?:c@1,2
Else softmax picks only one word:s@2,0 | Each looks for something else:s@2,1 | RoPE turns q and k by the place:s@2,2
Transformer > Why divide by √d?
Transformer > Why many heads?
Transformer > How does it know the order?
Why divide by √d? > Else softmax picks only one word
Why many heads? > Each looks for something else
How does it know the order? > RoPE turns q and k by the place
::

If one of these answers is not clear to you, read again: [query, key, value](query-key-value.html), [many heads](multi-head.html), [RoPE](rope.html).

## The KV cache
> tip: 30 seconds|"The model writes one token per pass, and each new token looks back at all earlier ones. Their keys and values cannot change, because the mask only allows looking back. So we store them and calculate only the new token. That makes writing hundreds of times cheaper, but it needs memory for each token of each user, and this memory decides how many users fit on a card."

::steps Two minutes about the KV cache
What is it? | "It is a notebook. The model writes down what it has calculated, so it never calculates it twice." | 0:00 an empty table
Which problem? | "A model writes one token per pass. For token 101 it looks back at 100 tokens. Without the notebook all of them are calculated again, every time. For an answer with 1,000 tokens that is about 500 times more work." | 0:10 rows, all red
How does it work? | "In attention, a new token needs its own query, and the keys and values of all earlier tokens. So we store keys and values, in every block. The new token calculates only its own three vectors, adds its key and value, and reads the rest." | 0:35 one red cell
Why is it correct? | "Because of the causal mask. An old token never sees a later one, so its key and value stay the same. The query is not stored, because nobody needs it again." | 1:00 arrows to the left
What does it cost? | "Memory: 2 times blocks times KV heads times head size times bytes. For Llama 3.1 8B that is 131 kilobytes per token, about 1 gigabyte for a chat with 8,000 tokens. About 50 such chats fit on a card with 80 gigabytes." | 1:20 the formula
What follows? | "So memory limits the users, and reading it limits the speed. From here come grouped heads, paging and prefix caching." | 1:45 three arrows
::

::cells Your drawing: red is calculated, grey is read
row Round 1: The:hot, capital:hot, of:hot, France:hot, is:hot
row Round 2: The:dim, capital:dim, of:dim, France:dim, is:dim, Paris:hot
row Round 3: The:dim, capital:dim, of:dim, France:dim, is:dim, Paris:dim, and:hot
::

::flow And here the next questions come from
KV cache:hl@0,1
Smaller:c@1,0 | Without gaps:c@1,1 | Shared:c@1,2
Fewer KV heads, MLA, 8 bits:s@2,0 | Blocks like pages:s@2,1 | Same beginning, one copy:s@2,2
KV cache > Smaller
KV cache > Without gaps
KV cache > Shared
Smaller > Fewer KV heads, MLA, 8 bits
Without gaps > Blocks like pages
Shared > Same beginning, one copy
::

The lessons: [fewer KV heads](mqa-gqa-mla.html), [fewer bits](kv-compression.html), [pages](paged-attention.html), [shared beginnings](prefix-caching.html).

## "What happens after I press Enter?"
A favourite, because it touches everything. One minute, along the time line:

::steps From the key to the last word
Text becomes tokens | the chat is put into a template with special marks | under 1 ms
Waiting for a place | the scheduler looks for free cache | 0 ms to seconds
Reading (prefill) | all tokens in one pass, limited by calculating. Ends with the first word | about 60 ms for 2,000 tokens
Writing (decode) | one token per pass, limited by the memory speed | about 10 ms per token
Choosing | temperature and top-p pick from the chances | each step
Back to you | token by token through an open connection | while it still writes
::

(The numbers are for Llama 3.1 8B on one H100 in a shared server.)

## How to practise
::flow Ten minutes a day
Say it out loud:hl@0,0 | Record it:s@1,0 | Listen to the weak places:c@2,0
Draw it without looking:ok@0,1 | Read that lesson again:db@2,1
Say it out loud > Record it
Record it > Listen to the weak places
Listen to the weak places > Read that lesson again
Read that lesson again > Draw it without looking
Draw it without looking > Say it out loud: tomorrow
::

- Do **not** learn the texts by heart. Learn the five parts and the one number, and use your own words. A learned text sounds learned.
- Explain it once to somebody who does not program. If they can say it back, it is good.
- Draw while you talk. Practise the drawing too, it must take less than a minute.
- Read the [fifteen wrong sentences](common-mistakes.html) once a week, so that none of them slips out.

> warn: If you do not know something|Say it, and show how you would find out: "I do not remember this number. The model has 32 blocks and 8 KV heads, so I can calculate it." That is a strong answer. A wrong number said with a firm voice is the weakest one.

!! Order for every explanation: what, why, how, cost, what follows. Two minutes, then ask back.
!! Transformer: equal blocks, each with attention (collect from earlier tokens) and a small network (think alone).
!! KV cache: keep keys and values, correct because of the causal mask, paid with memory.

?? Why should you end with "what follows from it"?
The next question often grows out of your last sentence, so you lead to a part that you know well.
?? Say in one sentence what a block of a transformer does.
Attention lets each token collect information from earlier tokens, then a small network works on each token alone.
?? Which sentence about the KV cache do many people forget?
That it is only correct because of the causal mask: old tokens never see new ones, so their keys and values do not change.
?? Which number do you say for the KV cache of Llama 3.1 8B?
131 kilobytes per token, about one gigabyte for 8,000 tokens.
?? What do you do if you do not know a number?
Say so, and calculate or estimate it from numbers that you know.
