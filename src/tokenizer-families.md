title: Tokenizer families and special tokens
sum: BPE, WordPiece and Unigram cut the same sentence differently. You learn the three names, the strange signs ▁ and Ġ and ##, and the hidden tokens that never appear on the screen.
words: wordpiece sentencepiece unigram byte-level bpe t5 llama gemma special tokens bos eos pad vocabulary size normalisation pretokenizer regex byte latent
---
You know [BPE](bpe.html) now. In job interviews you will also hear WordPiece, SentencePiece and Unigram. They all solve the same task: cut text into pieces from a fixed list. They differ in how the list is built and how they write down a space.

> ex: Three ways to cut a cake for a party|One cuts where most people have cut before. One cuts where a cut helps most. One begins with far too many pieces and throws away those that nobody takes. At the end there are pieces on the table in all three cases.

## One sentence, four real tokenizers
::tokens "Unbelievable! The cat naps." in four models
row BERT: unbelievable|!|the|cat|nap|##s|.
ids: 23653, 999, 1996, 4937, 18996, 2015, 1012
row T5: ▁Un|believable|!|▁The|▁cat|▁|naps|.
ids: 597, 31733, 55, 37, 1712, 3, 30771, 5
row Llama 3.1: Un|belie|vable|!| The| cat| n|aps|.
ids: 1844, 32898, 24694, 0, 578, 8415, 308, 2690, 13
row Gemma 3: Un|bel|ievable|!|▁The|▁cat|▁naps|.
ids: 2805, 8145, 179086, 236888, 669, 5866, 150843, 236761
::

You see: other pieces, other numbers, and sometimes other letters (BERT makes everything small first). A number from one list means nothing in another.

## The three methods
::stack How the list is built
cols: Method | Idea | Used by
{tcp} **BPE** | Start small. Join the most frequent pair, again and again | GPT, Llama, Qwen, DeepSeek, Gemma
{ip} **WordPiece** | Start small. Join the pair that makes the training text most likely, not simply the most frequent one | BERT and its family
{app} **Unigram** | Start with far too many pieces. Remove those that are missed least | T5 and some others
::

**SentencePiece** is not a fourth method. It is a program from Google that can do BPE or Unigram. Its special idea: it does not cut at spaces first. A space is just another sign, written as ▁. That is good for languages without spaces, such as Japanese.

::flow From a sentence to pieces: the four small steps inside
Raw text:c@0,0 | 1 Clean:s@1,0 | 2 Rough cut:s@2,0
Numbers:ok@0,1 | 4 Add special tokens:hl@1,1 | 3 Apply the merge rules:s@2,1
Raw text > 1 Clean
1 Clean > 2 Rough cut
2 Rough cut > 3 Apply the merge rules
3 Apply the merge rules > 4 Add special tokens
4 Add special tokens > Numbers
::

1. **Clean**: bring different ways to write the same letter into one form. BERT also makes all letters small.
2. **Rough cut**: a fixed rule splits at spaces, punctuation and between digits. No merge may cross such a border.
3. **Merge rules**: BPE, WordPiece or Unigram inside each rough piece.
4. **Special tokens** are added, for example for the start of the text.

Step 2 explains why the models treat numbers differently:

::tokens The number 1234567
row GPT-4o, Llama 3.1: 123|456|7
row Qwen3, Gemma 3: 1|2|3|4|5|6|7
row BERT: 123|##45|##6|##7
note: Single digits cost more tokens, but the model always sees them the same way.
::

## The strange signs
::note How the files write a space or a connection
Ġcat || BPE on bytes (GPT-2, Llama 3, Qwen): a space comes before "cat"
▁cat || SentencePiece (T5, Gemma): the same, with another sign
##s || WordPiece (BERT): **no** space. This piece belongs to the word before it
Ċ || BPE on bytes: a new line
::

These signs exist only in the files of the tokenizer. The model sees numbers.

## Special tokens: the road signs of a text
Some tokens never come from normal text. They give the model a signal.

::note Special tokens that you will really see
<|begin_of_text|> || **BOS**, start of the text (Llama 3.1). Some families have none
<|start_header_id|> <|im_start|> || a turn starts (Llama 3.1, Qwen3)
<|eot_id|> <|im_end|> || the turn ends: **stop writing here**
<think> </think> || start and end of the thoughts (Qwen3)
<tool_call> || now comes a call of a tool (Qwen3)
<|endoftext|> || end of a document in the training text (GPT, Qwen)
::

The end token (**EOS**, end of sequence) is the most important one. It is how a model finishes: it gives this token the highest chance, and the program stops. Without it the model would write until the limit is reached.

::seq How an answer ends
Model | Program
0>1: " enjoy"
0>1: "!"
0>1: <|eot_id|> || I have finished
1+: stops and shows the answer
::

> warn: Text that looks like a special token|A user types `<|eot_id|>` into the chat box. If the program turned it into the real special token, the user could end their own turn and write a false system message. So text of users must always be encoded as **normal** text, sign by sign.

## How large should the list be?
::stack Small or large vocabulary
cols: | 32,000 (Llama 2) | 128,000 (Llama 3) | 262,000 (Gemma 3)
{plain} Tokens per text | more | fewer | fewest, above all in other languages
{plain} Table at the start, model width 4096, BF16 | 0.26 GB | 1.05 GB | 2.1 GB
{plain} Scores to calculate per step | 32,000 | 128,000 | 262,000
{plain} Rare tokens | few | more | many, seen seldom in training
::

For a very large model the table hardly matters. For a small one on a phone it is a real part of the size. If the last table is the same as the first one, it counts only once. This trick is called [tied embeddings](embeddings.html).

## Can a model work without tokens?
Yes, on bytes directly. Then there are no strange pieces, but the text is about four times as long. Research models such as ByT5 (Google, 2021) and the Byte Latent Transformer (Meta, 2024) try it. The second one groups the bytes by itself: easy parts into long groups, hard parts into short ones. The well-known chat models still use tokens in 2026.

```python
from tokenizers import Tokenizer            # version 1.0

tok = Tokenizer.from_file("tokenizer.json").compile()   # file of the model
ids = tok.encode("Unbelievable! The cat naps.").ids
print([tok.id_to_token(i) for i in ids])
```
With the file of Llama 3.1 this prints `Un`, `belie`, `vable`, `!`, `ĠThe`, `Ġcat`, `Ġn`, `aps`, `.` and, in front of them, the start token.

## The official words
| They say | It means |
| **Byte-level** | It works on bytes, so it can write every character |
| **Normalization** | First write equal characters in the same way, for example é |
| **Pre-tokenizer** | Cuts the text at spaces and signs, before the real work |
| **Regular expression (regex)** | A pattern that describes a piece of text |
| **Padding token (PAD)** | Fills short texts, so that all in a batch have the same length |

!! BPE joins the most frequent pair, WordPiece the pair that helps most, Unigram starts large and removes pieces.
!! SentencePiece treats the space as a normal sign, so it needs no spaces between words.
!! The end-of-sequence token is how the model says that it has finished. The program stops when it appears.

?? What does Ġ mean in a vocabulary file?
A space before the piece, in tokenizers that work on bytes.
?? What do the signs ## mean in BERT?
The piece continues the word before it, without a space.
?? Which token tells the program to stop?
The end token (EOS), for example <|eot_id|> in Llama 3.1.
?? Name one advantage and one disadvantage of a larger vocabulary.
Texts become shorter, so fewer steps are needed. But the first and the last table grow, and there are more scores to calculate per step.
?? Why must text from users never be turned into special tokens?
They could write fake road signs, for example end their turn and pretend to be the system.
