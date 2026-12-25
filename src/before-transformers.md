title: Before the transformer: one word after the other
sum: Older models read a text like a person with a very small note pad. They forgot the beginning and could not use a graphics card well. These two problems explain why the transformer looks the way it does.
words: rnn lstm gru recurrent neural network n-gram history sequence bottleneck vanishing gradient attention is all you need 2017 parallel seq2seq bahdanau
---
Computers were writing text long before ChatGPT. To understand why the **transformer** changed everything, look for a few minutes at what came before. It is also a common first question in interviews: "Why did transformers replace RNNs?"

> ex: Whispering from ear to ear|Ten children sit in a row. The first one hears a story and whispers it to the next. Each child can keep only a few words in mind. At the end of the row the story is short and wrong. Older models handed on a text in this way, from word to word.

## Step 1: counting neighbours
The simplest model counts how often words follow each other. After "good" came "morning" 60 times and "idea" 30 times? Then "morning" gets the higher chance. This is called an **n-gram** model.

::tables Counting what follows "good"
[after good] word, times, chance
morning, 60, 60%
idea, 30, 30%
night, 10, 10%
::

It is quick, but it sees only two or three words back. In "The book that I bought in Paris last summer was very good" it knows nothing about a book.

## Step 2: a network with a memory (RNN)
A **recurrent neural network** (RNN) reads one word after the other. It has one [vector](vectors.html) as a memory. With each word it calculates a new memory from the old memory and the word.

::flow An RNN: the same small network again and again
The:c@0,1 | soup:c@1,1 | burned:c@2,1
memory 1:s@0,0 | memory 2:s@1,0 | memory 3:hl@2,0 | next word:ok@3,0
The > memory 1
soup > memory 2
burned > memory 3
memory 1 > memory 2
memory 2 > memory 3
memory 3 > next word
::

That is elegant: a text of any length, always the same small network. But there are two serious problems.

## Problem 1: it forgets
The memory has a fixed size, for example 1,000 numbers. Everything that was ever read must fit in. Each new word overwrites a little. If only 90% of an old thought survives each step, this is what remains:

::plot What is left of the first word after n more words, if each step keeps 90%
x: words later
y: percent left
xt: 0=0, 10=10, 20=20, 30=30, 40=40, 50=50
yt: 0=0, 25=25, 50=50, 75=75, 100=100
line first word [hot]: 0 100, 5 59, 10 34.9, 15 20.6, 20 12.2, 30 4.2, 40 1.5, 50 0.5
mark 20 12.2 ar: after 20 words only 12% is left
::

The **LSTM** (1997) helped. It has small gates that decide what to keep and what to throw away. For twenty years it was the best tool for language. But several hundred words were still too much for it.

## Problem 2: it must wait
Memory 3 needs memory 2, and memory 2 needs memory 1. So nothing can happen at the same time. A graphics card with [thousands of cores](gpu-basics.html) is nearly idle.

::lanes Learning from a text with six words: who can work at the same time?
x: 0, 1, 2, 3, 4, 5, 6 steps
lane RNN :: 0-1 word 1; 1-2 word 2; 2-3 word 3; 3-4 word 4; 4-5 word 5; 5-6 word 6
lane Transformer :: 0-1 all 6:ok
::

::bars Steps that must wait for each other, for a text with 1,000 words
RNN, one layer | 1,000 | 1000 | hot
Transformer with 32 blocks | 32 | 32 | good
::

A model that learns 30 times quicker can read 30 times more text in the same time. That is why this point was at least as important as the memory.

## Step 3: looking back (attention)
In 2014 a team that worked on translation had an idea. Why squeeze the whole sentence into one memory? Keep **all** the memories, one per word, and let the model look back at the ones that matter right now. They called it **attention**.

::arcs While writing the word "it", the model looks back directly
words: The, soup, burned, because, Ben, forgot, it
from 6: 0 0.02, 1 0.62 hot, 2 0.10, 3 0.03, 4 0.12, 5 0.11
label: no row of memories in between: every word can be reached in one step
::

In 2017 eight researchers at Google went one step further. If looking back works so well, do you still need the memory that goes from word to word? They took it away. The paper is called **"Attention Is All You Need"**, and the new model was the transformer.

::steps The way to today's models
1997: LSTM | A memory with gates | forgets later
2014: attention | An RNN that can also look back | better translations
2017: transformer | Only attention, no memory chain | everything at the same time
2018: GPT and BERT | Transformers that learn from huge amounts of raw text | one model for many tasks
2020: GPT-3 | 175 billion parameters | writes nearly like a person
2022: ChatGPT | The same idea, trained to be an assistant | the world joins in
::

## RNN and transformer side by side
::stack What was won, and what it costs
cols: | RNN / LSTM | Transformer
{good} Far words | fade away step by step | reached in one step
{good} Training | one word after the other | all words at the same time
{warm} Work for n words | grows with n | the attention part grows with n × n
{warm} Memory while writing | one small vector | a note about **every** earlier word
::

The last two lines are the price. A transformer must keep something for every earlier word. That is the [KV cache](kv-cache.html), and most of the inference part of this course is about paying this price cleverly.

> note: The old idea is coming back|New models such as [Mamba](mamba.html) use a memory of fixed size again, but one that can be trained in parallel. Some large models of 2025 and 2026 mix both kinds of blocks to save memory with very long texts.

## The official words
| They say | It means |
| **Vanishing gradient** | The learning signal fades on the long way back, so early words teach little |
| **Hidden state** | The memory that goes from word to word |
| **Information bottleneck** | The whole sentence must fit into one vector |
| **Sequence to sequence (seq2seq)** | One text in, another text out, for example a translation |
| **GRU** | A simpler LSTM with fewer gates |
| **Bahdanau attention** | The first attention, for translation, in 2014 |

!! RNNs read word by word into one fixed memory, so they forget far words and cannot use a GPU in parallel.
!! Attention lets every token reach every earlier token in one step.
!! The price of the transformer is attention work that grows with the square of the length, and a cache with an entry for each token.

?? Why does an RNN forget the beginning of a long text?
Everything must fit into one memory of fixed size, and every new word changes this memory.
?? Why is an RNN slow to train on a GPU?
Each step needs the result of the step before, so the words cannot be calculated at the same time.
?? What did the attention idea of 2014 change?
The model could look back at the states of all earlier words directly, instead of only at one final memory.
?? What is missing in a transformer compared with an RNN that has attention?
The memory chain from word to word. Only the attention and the feed-forward parts are left.
?? Name one disadvantage of the transformer.
The work of attention grows with the square of the text length, and it needs memory for every earlier token.
