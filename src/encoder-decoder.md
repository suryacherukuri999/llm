title: Encoder, decoder, or both: three families
sum: BERT reads, GPT writes, T5 does both. All three are built from the same blocks. The difference is only who may look at whom.
words: encoder decoder encoder-decoder bert gpt t5 bart whisper cross-attention masked language model bidirectional seq2seq translation embeddings classification
---
"Transformer" is a construction kit. Out of the same blocks you can build three kinds of machines. You will hear the names in every interview, so you should know them in one minute.

> ex: Three jobs in an office|One person reads letters and puts them into the right folder. One writes letters. The third translates: first read the whole letter, then write it new. Reader, writer, translator: encoder, decoder, encoder-decoder.

## The only difference: who may look at whom
::matrix The same six words, two rules
[encoder: everybody sees everybody] nonum
cols: 1, 2, 3, 4, 5, 6
rows: 1, 2, 3, 4, 5, 6
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
1:cool, 1:cool, 1:cool, 1:cool, 1:cool, 1:cool
op or
[decoder: only backwards] nonum
cols: 1, 2, 3, 4, 5, 6
rows: 1, 2, 3, 4, 5, 6
1:ok, 0:dim, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 0:dim, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 0:dim, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 0:dim, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 0:dim
1:ok, 1:ok, 1:ok, 1:ok, 1:ok, 1:ok
::

An **encoder** has no [causal mask](causal-mask.html). Each word sees what comes before and after it. That is best for understanding. But it cannot write, because it always needs the whole text.

A **decoder** has the mask. It sees only the past, so it can always add one more word.

## Family 1: encoders (BERT)
**BERT** (Google, 2018) learned with a gap text: 15% of the words were hidden, and it had to guess them from both sides.

::tokens The exercise of BERT: find the hidden word
row Text: The| soup|[MASK]{hot}| because| Ben| forgot| it|.
row Answer: burned{ok}
::

The result is not a new text but good vectors: one for each word, or one for the whole text. Small encoders with 100 to 400 million parameters still do a lot of work in companies in 2026: sorting mails, finding names, [searching by meaning](vector-search.html), checking for bad content. They need one single forward pass and run in milliseconds.

## Family 2: decoders (GPT, Llama, Qwen, Claude, Gemini)
They learn to guess the next word. That is all this course is mostly about. A decoder can also do the jobs of the others: you write the task into the prompt. "Is this mail spam? Answer yes or no."

## Family 3: both together (T5, BART, Whisper)
The first transformer of 2017 was a translator. An encoder reads the whole German sentence. A decoder writes the English one, word by word. Between them there is a bridge: **cross-attention**.

::flow An encoder-decoder translates "Die Suppe ist heiß"
Die Suppe ist heiß:c@0,0 | Encoder:s@1,0 | Vectors of the German words:db@2,0
The soup is:c@0,1 | Decoder:hl@1,1 | hot:ok@2,1
Die Suppe ist heiß > Encoder
Encoder > Vectors of the German words
Vectors of the German words => Decoder: cross-attention
The soup is > Decoder
Decoder > hot
::

In cross-attention the **queries** come from the text that is being written, the **keys and values** from the text that was read.

::matrix Cross-attention: each new English word looks at the German words
[who looks where] heat max=1
cols: Die, Suppe, ist, heiß
rows: The, soup, is, hot
0.82, 0.12, 0.03, 0.03
0.05, 0.88, 0.04, 0.03
0.03, 0.05, 0.86, 0.06
0.02, 0.06, 0.05, 0.87
note: Example weights. The German sentence is read once and then used in every step.
::

This form is still the best when input and output are clearly two different things: speech to text (Whisper reads sound and writes words), or translation. You meet cross-attention again in picture models, where the picture looks at your text. See [diffusion](diffusion.html).

## All three side by side
::stack Three families
cols: | Encoder | Decoder | Encoder-decoder
{plain} May look | both ways | only back | reader both ways, writer back + reader
{plain} Learns by | filling gaps | guessing the next word | repairing or translating text
{plain} Gives | vectors, labels | new text | new text from a given one
{plain} Examples | BERT, RoBERTa, ModernBERT | GPT, Llama, Qwen, DeepSeek | T5, BART, Whisper
{plain} Steps for an answer | one | one per token | one for reading, one per token
::

## Why did the decoders win?
::steps Three reasons
One exercise for everything | "Guess the next word" needs no labels and uses every text in the world | cheap data
More to learn per text | A decoder learns at every place, BERT only at the 15% that are hidden | better use
One model for all tasks | You describe the task in words instead of building a new model | simple
::

> tip: Which one should you take?|Sort, score, search or find something: a small encoder is quicker and up to a hundred times cheaper. Write, explain, talk, plan: a decoder. Speech to text: an encoder-decoder.

::bars One job, two models: is this mail spam?
Small encoder (0.1 billion parameters), 1 step | 1 unit of work | 1 | good
8B decoder, 1 word as the answer | about 80 units | 80 | hot
::

## The official words
| They say | It means |
| **Bidirectional** | Every word sees both sides |
| **Masked language modelling (MLM)** | BERT's exercise: guess the hidden words |
| **Causal language modelling** | GPT's exercise: guess the next word |
| **Sequence to sequence (seq2seq)** | One text in, another text out |
| **Text classification** | Sorting texts, for example into "spam" and "no spam" |

!! An encoder sees both directions and gives vectors. A decoder sees only the past and writes text.
!! Cross-attention takes the queries from the writer and the keys and values from the reader.
!! Decoder-only models won because guessing the next word needs no labels and one model can do every task.

?? Why can BERT not simply write a text?
It was trained to see the words on both sides. When writing, the right side does not exist yet.
?? Where do the keys and values come from in cross-attention?
From the encoder, that is from the text (or sound, or picture) that was read.
?? Which family would you choose to sort a million mails?
A small encoder: one forward pass per mail, very cheap.
?? What does BERT learn from?
From texts with about 15% hidden words, which it must guess from both sides.
?? Which family does Whisper belong to, and why?
Encoder-decoder: it reads sound with an encoder and writes text with a decoder.
