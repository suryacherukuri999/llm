title: BPE: how the list of tokens is made
sum: Start with single letters. Join the pair that appears most often. Repeat a hundred thousand times. That is byte pair encoding, and you will do it by hand on five words.
words: byte pair encoding bpe merge rules vocabulary training tokenizer utf-8 bytes merges pairs frequency subword algorithm code encode
---
Who decided that "ing" is a token? Nobody. A small program counted a very large amount of text and found out which letters like to stand together. The method is called **byte pair encoding**, short **BPE**. Nearly all large language models use it.

> ex: Stamps instead of a pen|You write hundreds of invoices by hand. After a while you notice that you write "Total" all the time, so you let someone make a stamp for it. Then a stamp for "Thank you". You always make the stamp that saves the most writing. BPE makes such stamps for letters.

## Step by step with five words
Say this is all the text we have, with the number of times each word appears. At the start every word is cut into single letters.

::stack The training text
cols: Word | How often | Cut into letters
{plain} now | 8 | n o w
{plain} snow | 6 | s n o w
{plain} know | 5 | k n o w
{plain} going | 4 | g o i n g
{plain} knowing | 3 | k n o w i n g
::

Now count all neighbours. The pair n + o stands in now (8), snow (6), know (5) and knowing (3): together 22 times. No other pair is more frequent (o + w has 22 too, the first one wins). So n and o are glued together. Then you count again.

::steps The first six merges
n + o becomes no | found 22 times | rule 1
no + w becomes now | found 22 times | rule 2
k + now becomes know | found 8 times | rule 3
i + n becomes in | found 7 times | rule 4
in + g becomes ing | found 7 times | rule 5
s + now becomes snow | found 6 times | rule 6
::

Watch how one word shrinks while the rules are found.

::cells "knowing" after each rule
row Start: k, n, o, w, i, n, g
row After 1: k, no:hot, w, i, n, g
row After 2: k, now:hot, i, n, g
row After 3: know:hot, i, n, g
row After 4: know, in:hot, g
row After 5: know, ing:ok
::

Each merge adds one new piece to the list. A real tokenizer begins with 256 pieces and stops when the list is as long as you want, for example after 50,000 or 200,000 merges.

::bars Real numbers: where the 50,257 tokens of GPT-2 come from
Single bytes at the start | 256 | 256
Merges | 50,000 | 50000 | good
Special token for "end of text" | 1 | 1
::

## Using the finished list
A new text is cut with the **same rules in the same order**. The word "snowing" was not in our training text. That is no problem.

::cells A word that was never seen before: snowing
row Letters: s, n, o, w, i, n, g
row Rule 1 and 2: s, now:hot, i, n, g
row Rule 4 and 5: s, now, ing:hot
row Rule 6: snow:ok, ing:ok
note: Two known pieces. The model can guess what the new word means.
::

And "snowman" becomes snow, m, a, n. Nothing can fail: in the worst case the single letters are left.

## Why "byte"?
The world has more than 150,000 different characters: letters, Chinese signs, smileys. You would not want to start with all of them. But in a computer every character is stored as one to four **bytes** (the standard is called UTF-8), and there are only 256 different bytes. So the list starts with these 256.

::cells Bytes make every character possible
row a: 97
row é: 195, 169
row 猫 (cat): 231, 140, 171
row 🙂: 240, 159, 153, 130:hot
note: Every text in the world is a row of numbers from 0 to 255. So no text can be unknown.
::

A rare smiley may become several tokens. Then the model needs several steps to write one single picture. Programs that show text word by word must wait until the last byte is there. You will meet this again in [streaming](streaming.html).

## What the first real merges look like
The first tokens after the 256 bytes in GPT-2 are, in this order:

::tokens The first ten merges of GPT-2, a picture of English
row Pieces:  t| a|he|in|re|on| the|er| s|at
ids: 256, 257, 258, 259, 260, 261, 262, 263, 264, 265
::

"The" with a space already has number 262, because it is the most common English word. In a tokenizer made for program code, long rows of spaces come very early.

## The whole algorithm in Python
```python
from collections import Counter

corpus = {"now": 8, "snow": 6, "know": 5, "going": 4, "knowing": 3}
words = {w: list(w) for w in corpus}          # start: single letters

def count_pairs():
    pairs = Counter()
    for w, n in corpus.items():
        for pair in zip(words[w], words[w][1:]):
            pairs[pair] += n
    return pairs

def merge(parts, pair):                       # glue this pair wherever it stands
    out, i = [], 0
    while i < len(parts):
        if tuple(parts[i:i + 2]) == pair:
            out.append(parts[i] + parts[i + 1]); i += 2
        else:
            out.append(parts[i]); i += 1
    return out

rules = []
for step in range(6):
    best, n = count_pairs().most_common(1)[0]
    rules.append(best)
    words = {w: merge(p, best) for w, p in words.items()}
    print(best, n)                            # ('n', 'o') 22   ('no', 'w') 22   ...

def encode(word):
    parts = list(word)
    for pair in rules:                        # same rules, same order
        parts = merge(parts, pair)
    return parts

print(encode("snowing"))                      # ['snow', 'ing']
print(encode("snowman"))                      # ['snow', 'm', 'a', 'n']
```

## What it costs
Finding the rules is done once, before the model is trained, on a few CPUs. Cutting a text later is quick: a good library cuts more than a million tokens per second. Still, on a busy server with very long prompts it is real work for the CPU.

> warn: You cannot change the list later|The model learned what number 9059 means. If you change the vocabulary, its first and its last table no longer fit. That is why the tokenizer is chosen before the training starts, and you can only add a few new special tokens afterwards.

## The official words
| They say | It means |
| **Pair frequency** | How often two pieces stand side by side |
| **Subword tokenizer** | It cuts rare words into known pieces |
| **Byte-level BPE** | It starts from the 256 bytes, so no character is unknown |

!! BPE starts with single bytes and joins the most frequent neighbour pair again and again, until the vocabulary is full.
!! New text is cut by applying the same merge rules in the same order.
!! Because it starts from 256 bytes, no text can ever be unknown.

?? What does BPE count in each round?
How often every pair of neighbouring pieces appears in the training text.
?? What happens to a word that was never in the training text?
The rules are applied to its letters. It becomes several known pieces, in the worst case single bytes.
?? Why start with bytes and not with characters?
There are only 256 bytes, but more than 150,000 characters. With bytes every text can be written.
?? How many merges does a BPE vocabulary of 50,257 tokens have if it also has 256 bytes and 1 special token?
50,000.
?? When are the merge rules made?
Once, before the model is trained. After that they never change.
