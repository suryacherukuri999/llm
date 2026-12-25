title: What is an LLM (large language model)?
sum: A program that has read a huge amount of text and guesses the next piece, again and again. This one trick gives us chats, code and translations.
words: llm large language model what is gpt chatgpt claude gemini llama next word prediction neural network parameters weights generative ai autoregressive generation base idea
---
A **large language model** (LLM) is a program that gets some text and guesses **what comes next**. Not the whole answer, only the next small piece. Then it adds this piece to the text and guesses again. ChatGPT, Claude, Gemini and Llama all write this way.

> ex: A friend who finishes your sentences|You say "Could you please pass me the ..." and your friend says "salt" before you do. The friend did not look it up anywhere. They have heard thousands of such sentences at the table. An LLM is this friend, only it has read trillions of words.

## One guess
You give it "The capital of France is". The model does not answer with one word. It gives **every** word it knows a chance.

::bars The chances for the next word after "The capital of France is" (example numbers)
Paris | 92% | 92 | good
a | 2% | 2
located | 1.5% | 1.5
Lyon | 1% | 1
known | 0.5% | 0.5
all others together | 3% | 3
::

Then a small, simple program picks one word from this list, usually a likely one. How it picks is a topic of its own: [choosing the next token](next-token.html).

## The loop that writes a whole answer
::flow One round of the loop gives one more word
Text so far:c@0,0 | Model:hl@1,0 | Chances for every word:s@2,0
Text plus one word:ok@0,1 | Pick one:p@2,1
Text so far > Model
Model > Chances for every word
Chances for every word > Pick one
Pick one > Text plus one word: Paris
Text plus one word > Text so far: again
::

::cells Four rounds: each time the text is one word longer
row Round 1: The, capital, of, France, is, Paris:new
row Round 2: The, capital, of, France, is, Paris, and:new
row Round 3: The, capital, of, France, is, Paris, and, it:new
row Round 4: The, capital, of, France, is, Paris, and, it, lies:new
::

This is called **autoregressive** writing: every new piece depends on all the pieces before it. Two things follow from it:

- The answer appears word by word because it is **made** word by word. It is not a show effect.
- A wrong word stays in the text, and all later words build on it.

The pieces are in fact not words but **tokens**: a token is a short word or a part of a longer word. Each one has a number.

::tokens The same sentence as the model sees it: five tokens and their numbers (cut by the tokenizer of GPT-4o)
row Tokens: The| capital| of| France| is
ids: 976, 9029, 328, 10128, 382
::

## What is inside? Only numbers
There are no stored sentences and no list of facts in an LLM. There are billions of plain numbers, and a fixed recipe that says how to multiply your text with them. These numbers are called **parameters** or **weights**.

::flow What happens inside for one guess
"The capital of France is":c@0,0 | Text as numbers:s@1,0
One score for every word:s@0,1 | Billions of multiplications with the weights:hl@1,1
Chances:ok@0,2
"The capital of France is" > Text as numbers
Text as numbers > Billions of multiplications with the weights
Billions of multiplications with the weights > One score for every word
One score for every word > Chances
::

Nobody typed these numbers in. At first they are random and the model talks nonsense. Then it practises:

::steps How the numbers find their values
Take real text and hide the next word | "The cat sat on the ..." | hidden: mat
Let the model guess | It says "roof" with 30% and "mat" with 5% | not good
Change all numbers a tiny bit | So that "mat" gets a little more next time | 5% becomes 6%
Do it again | With trillions of tokens, for weeks or months | training
::

The aim is simple, but what grows from it is not. To guess the next word well, the model has to pick up grammar, facts, arithmetic, program code and the way people argue. How this works in detail: [next token loss](next-token-loss.html).

## Why "large"?
Three things are large at the same time.

::stack The three large things, with a real example
cols: What | In plain words | Llama 3.1 405B, from 2024
{tcp} Parameters | How many numbers it can turn | 405 billion
{ip} Training text | How much it has read | About 15 trillion tokens
{eth} Computing | How long the graphics cards worked | About 31 million card hours
::

::bars Parameters of well-known models over the years
scale: log
GPT-2 (2019) | 1.5 billion | 1.5
GPT-3 (2020) | 175 billion | 175
Llama 3.1 405B (2024) | 405 billion | 405
DeepSeek-V3 (2024) | 671 billion | 671
Kimi K2 (2025) | 1 trillion | 1000
DeepSeek-V4-Pro (2026) | 1.6 trillion | 1600
Kimi K3 (2026) | 2.8 trillion | 2800 | hot
::

More is not always better. The text it learned from and the training after it count just as much. And the newest giants use only a small part of their numbers for each word: [mixture of experts](mixture-of-experts.html).

## What it is not
::stack Three things that can all answer a question
cols: | Database | Search engine | LLM
{plain} What is stored | Rows with exact values | Copies of web pages | Billions of learned numbers
{plain} What you get | Exactly what was stored | A list of pages | New text, written word by word
{plain} Same question twice | Same answer | Nearly the same list | Often other words
{plain} Yesterday's news | If somebody wrote it in | Yes | Only if you put it into the question
{hot} When it does not know | "Nothing found" | Few results | Often a wrong answer that sounds right
::

> warn: Likely is not the same as true|The model picks what is **likely** to follow, and nobody inside checks if it is true. A wrong answer that sounds right is called a **hallucination**. Why it happens and [what helps](hallucination.html) has a lesson of its own.

| Strong | Weak |
|---|---|
| Write, shorten, translate, explain | Exact facts without a source |
| Write and repair program code | Long sums in the head |
| Pull facts out of a text you give it | News after its training |
| Follow instructions in plain language | Saying "I do not know" |

## What the letters GPT mean
::note GPT, letter by letter
Generative || It produces something new: text
Pre-trained || It first learned from a huge heap of text, before it got any special job
Transformer || The kind of machine inside. Google published it in 2017
::

## The road ahead
::flow This course from left to right: first how it works, then how to make it fast
Text into numbers:s@0,0 | The transformer:hl@1,0 | Choose the next word:s@2,0
Serve many people:ok@2,1 | Make it small and quick:ok@1,1 | Inference from the inside:hl@0,1
Text into numbers > The transformer
The transformer > Choose the next word
Choose the next word > Inference from the inside
Inference from the inside > Make it small and quick
Make it small and quick > Serve many people
href Text into numbers=tokens.html | The transformer=whole-model.html | Choose the next word=next-token.html | Serve many people=batching.html | Make it small and quick=quantization.html | Inference from the inside=prefill-decode.html
::

## The official words
| They say | It means |
| **Generative AI** | Models that make new things: text, pictures, sound |
| **Foundation model** | A large model for many tasks, which others adapt to special ones |
| **Base model** | It only continues texts. It has not yet learned to answer |
| **Natural language processing (NLP)** | The field that works with human language on computers |

!! An LLM is one huge neural network with a single task: predict the next token. It writes by predicting one token, adding it to the text, and predicting again.
!! Its knowledge sits in billions of learned weights, not in a table. That is why it can be fluent and wrong at the same time.
!! "Large" means three things at once: many parameters, trillions of training tokens, and a lot of computing.

?? What does an LLM give back in one round?
A chance for every token it knows. A separate small step then picks one of them.
?? Why does the answer appear word by word on the screen?
Because it is made that way. Each new token needs all tokens before it, so they can only come one after the other.
?? What is a parameter?
One learned number inside the model. All parameters together decide which next token gets which chance.
?? Why can the same question give two different answers?
Because the next token is usually drawn from the list of chances, not always the top one. From the first different token on, the whole text goes another way.
?? A model says something wrong with full confidence. What happened?
It chose what was likely to follow in the text it has seen. It has no built-in check for truth.
