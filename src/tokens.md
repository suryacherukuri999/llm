title: Tokens: the pieces of text a model reads
sum: A model never sees letters or words. It sees pieces with numbers, called tokens. They decide what a request costs, how long a text may be, and why a model is bad at counting letters.
words: token tokenizer tokenization vocabulary subword token id count tokens price strawberry letters words characters language cost tiktoken
---
A model can only calculate. So the first step of every request is to turn text into numbers. The text is cut into pieces, and each piece has a fixed number in a long list. Such a piece is a **token**, the list is the **vocabulary**, and the program that does the cutting is the **tokenizer**.

> ex: A box of building bricks|A box has large bricks for walls you build often, and tiny ones for everything unusual. "house" is one large brick. A strange name is put together from many small ones. With one box you can build every word in the world.

::tokens One sentence, cut by the tokenizer of GPT-4o. The dot stands for a space
row You write: Un|bel|ievable|!| The| cat| naps|.
ids: 2265, 9880, 45794, 0, 623, 9059, 132513, 13
note: "cat" is one token. "Unbelievable" is rarer and gets three.
::

## The way in and the way out
::flow Text goes in, text comes out, but the model sees only numbers
Your text:c@0,0 | Tokenizer:s@1,0 | Token numbers:p@2,0
Text on the screen:ok@0,1 | Tokenizer, backwards:s@1,1 | The model:hl@2,1
Your text > Tokenizer
Tokenizer > Token numbers
Token numbers > The model
The model > Tokenizer, backwards: number of the next token
Tokenizer, backwards > Text on the screen
::

The tokenizer is a normal, small program. It runs on the CPU and has nothing to learn while you chat. But model and tokenizer belong together: number 9059 means " cat" only in this one list. In another model the same number is a completely different piece.

## Why not whole words? Why not single letters?
::stack Three ways to cut a text
cols: Pieces | Good | Bad
{hot} Whole words | Short lists of numbers | Millions of words in all languages. A new name or a typing error is not in the list
{warm} Single letters | A tiny list, nothing is ever missing | Very long lists of numbers. Every step of the model costs time
{good} **Parts of words** | Common words are one piece, rare ones are built from several | Some strange effects, see below
::

::bars "The quick brown fox jumps over the lazy dog." in the three ways
Letters | 44 pieces | 44 | hot
Tokens | 10 pieces | 10 | good
Words | 9 pieces | 9
::

Tokens are nearly as short as words and as flexible as letters. How the list is made is the next lesson: [BPE](bpe.html).

## How large is the list?
::bars Tokens in the vocabulary
GPT-2 (2019) | 50,257 | 50257
Llama 3.1 | 128,256 | 128256
Qwen3 | 151,936 | 151936
GPT-4o | about 200,000 | 200000 | good
::

A larger list makes texts shorter, so the model needs fewer steps. The price: a larger table at the start and at the end of the model.

> tip: Rule of thumb for English|One token is about 4 characters, or about three quarters of a word. 1,000 words are about 1,330 tokens. A page of a book has 400 to 500 tokens.

## The same word can be different tokens
The space in front belongs to the token, and capital letters count. To the model these are four different numbers. Only training teaches it that they mean nearly the same.

::tokens Four times "hello"
row Small letters: hello
ids: 24912
row With a space before it:  hello
ids: 40617
row Capital first letter: Hello
ids: 13225
row All capitals: HEL|LO
ids: 111642, 2699
::

## Three effects you should be able to explain
**1. Counting letters.** Ask a small model how many times the letter r is in "strawberry". It sees three numbers, not ten letters. It can only answer if it has learned the spelling of these pieces.

::tokens What the model sees of "strawberry"
row Pieces: st|raw|berry
ids: 302, 1618, 19772
::

**2. Long numbers.** GPT-4o cuts digits in groups of up to three, from the left. In 1234567 the pieces are 123, 456 and 7. On paper you would write 1,234,567. That makes adding harder for the model.

::tokens A long number is cut from the left
row Pieces: 123|456|7
ids: 7633, 19354, 22
::

**3. Other languages cost more.** If the list was made mostly from English texts, other scripts fall into many small pieces. Newer lists are much fairer.

::stack "Good morning, how are you?" in tokens: an old list and a newer one
cols: Language | GPT-2 (2019) | GPT-4o (2024)
{good} English | 7 | 7
{plain} German | 12 | 9
{plain} Arabic | 24 | 8
{plain} Japanese | 26 | 10
{warm} Hindi | 37 | 9
{hot} Telugu | 68 | 10
::

## Why tokens matter for speed and money
Everything about a model is counted in tokens: the price, the length limit, and the time.

::stack What is counted in tokens
cols: What | How | Lesson
{tcp} Price | So much per million tokens. An answer token costs more than a question token | [cost](cost-per-token.html)
{ip} Length | Question and answer together must fit in, for example, 128,000 tokens | [context window](context-window.html)
{hot} Time | The model makes **one step for each answer token** | [prefill and decode](prefill-decode.html)
{app} Memory | Each token of the chat takes space on the card | [size of the KV cache](kv-cache-size.html)
::

So a tokenizer that needs 20% fewer tokens for the same answer makes the same model 20% faster and cheaper, without any new hardware.

## Count them yourself
```python
import tiktoken                       # the tokenizer library of OpenAI

enc = tiktoken.get_encoding("o200k_base")          # the list of GPT-4o
ids = enc.encode("Unbelievable! The cat naps.")
print(len(ids), ids)                  # 8 [2265, 9880, 45794, 0, 623, 9059, 132513, 13]
print([enc.decode([i]) for i in ids]) # ['Un', 'bel', 'ievable', '!', ' The', ' cat', ' naps', '.']
print(enc.decode(ids))                # Unbelievable! The cat naps.
```

> warn: Always count with the right tokenizer|The same text has a different length in every model family. If you check the limit with the wrong list, a request can be too long although your count says it fits.

## The official words
| They say | It means |
| **Tokenization** | Cutting a text into tokens |
| **Subword** | A piece of a word that occurs often |
| **Token ID** | The number of a token in the list |
| **Vocabulary size** | How many tokens the list has |
| **Out-of-vocabulary word** | A word that the list does not have. With small pieces it can still be written |

!! A token is a piece of text with a fixed number: often a short word, or a part of a longer one.
!! Tokenizer and model belong together, because the numbers mean something else in every vocabulary.
!! Price, context length, memory and time are all counted in tokens. Each answer token is one step of the model.

?? Why does a model not simply use whole words?
There are too many of them, and new names or typing errors would not be in the list. Pieces can build every word.
?? About how many tokens are 1,000 English words?
About 1,330: a token is roughly three quarters of a word.
?? Why can a model fail to count the letters in a word?
It sees the numbers of a few pieces, not the single letters.
?? Why was the same sentence more expensive in Hindi than in English with old tokenizers?
The vocabulary was built mostly from English text, so Hindi fell into many small pieces.
?? Why does it matter for speed how many tokens an answer has?
The model makes one full step for each answer token.
