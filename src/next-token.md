title: Sampling: from scores to the next word
sum: The model never says a word. It gives a score to every token, and a small program picks one. Then everything starts again. Here is this loop, with all the ways it can stop.
words: logits sampling greedy decoding beam search autoregressive generation loop eos stop sequence max tokens next token prediction decoding strategy
---
At the end of the [transformer](whole-model.html) there is a list with 128,256 scores, one for each token. These raw scores are called **logits**. The model has done its job. What happens now is done by a small program around it: choose one token, write it, and ask the model again.

> ex: A friend who gives tips|You play a word game. For every round your friend gives you a list: "Paris 83 points, Lyon 5 points, London 4 points." But **you** put the card on the table. Your friend sees which card you took and makes the next list. The model is the friend, the program is you.

## The loop
::flow One round for each token
Text so far:c@0,0 | Model:hl@1,0 | Scores:p@2,0
New token:ok@0,1 | Choose:w@1,1 | Chances:p@2,1
Text so far > Model
Model > Scores: logits
Scores > Chances: softmax
Chances > Choose
Choose > New token
New token > Text so far: add
::

This way of writing is called **autoregressive**: each new token depends on all tokens before it, also on those that the model has written itself. For 500 tokens the loop runs 500 times. No token can be started before the one before it is ready. That is the deep reason why writing is slow, and why there are so many tricks in the [inference chapters](prefill-decode.html).

::tokens Four rounds after "The capital of France is"
row Round 1:  Paris{hot}
row Round 2:  Paris|,{hot}
row Round 3:  Paris|,| a{hot}
row Round 4:  Paris|,| a| city{hot}
::

## How to choose: three ways
### 1. Always the best one (greedy)
Take the token with the highest chance. It is simple and gives (nearly) the same answer every time. Good for facts, code and data. For stories it can become boring or fall into a loop: "I think that I think that I think that".

### 2. Draw lots (sampling)
Take a token at random, but by its chance: 83% Paris, 5% Lyon. So the text becomes livelier, and each answer is a bit different. Nearly all chat programs do this. How to control it stands in [temperature](temperature.html).

::bars The same list, chosen 1,000 times by sampling
sunny | 451 times | 451 | good
cloudy | 274 times | 274
rainy | 166 times | 166
cold | 101 times | 101
purple | 8 times | 8 | hot
::

### 3. Keep several drafts (beam search)
Greedy looks only one step ahead. Sometimes the best first word leads to a weak sentence. Look at this tiny tree with two steps:

::tree The best first step is not always the best sentence
start
  A, 50%
    A x, 20% in total
    A y, 15% in total
  B, 40%*
    B x, 36% in total*
    B y, 2% in total
::

Greedy takes A, because 50% is more than 40%. The best it can reach is 0.5 × 0.4 = 20%. Over B you would get 0.4 × 0.9 = 36%. **Beam search** keeps the best few drafts (for example 4) at each step and compares whole sentences.

::stack Three ways to choose
cols: Way | Good for | Not good for
{good} Greedy | facts, code, tests | long free texts: repeats itself
{tcp} Sampling | chat, ideas, stories | when it must be the same every time
{warm} Beam search | translation, speech to text | chat: costs several times as much, and sounds flat
::

Large chat models hardly ever use beam search. Four drafts need four times the work, and people like the results of sampling better.

## How does it end?
The loop needs a reason to stop. There are three.

::flow After every token the program asks three questions
New token:c@0,1 | Is it the end token?:p@1,0 | Stop text found?:p@1,1 | Limit reached?:p@1,2
finished, reason stop:ok@2,0 | finished, reason length:bad@2,2
New token > Is it the end token?
New token > Stop text found?
New token > Limit reached?
Is it the end token? > finished, reason stop: yes
Stop text found? > finished, reason stop: yes
Limit reached? > finished, reason length: yes
::

1. **The end token.** The model itself gives the highest chance to "end of turn" when it has said everything. See [special tokens](tokenizer-families.html).
2. **A stop text.** You can say: stop as soon as you write "###" or an empty line.
3. **The limit** (`max_tokens`). The answer is simply cut off, even in the middle of a word.

> warn: Always read the finish reason|An API tells you why it stopped. `stop` means: finished by itself. `length` means: cut off. If your program reads a cut answer as a complete one, you get broken code or half a JSON. In most cases the limit was too low.

## The loop in Python
```python
import numpy as np

words = ["sunny", "cloudy", "rainy", "cold", "purple", "<end>"]
rng = np.random.default_rng(7)

def model(text):                       # a fake model: gives six scores
    return np.array([2.0, 1.5, 1.0, 0.5, -2.0, len(text) - 3.0])

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

text, limit, reason = [], 20, "length"
while len(text) < limit:
    chances = softmax(model(text))
    token = words[rng.choice(len(words), p=chances)]    # sampling
    # token = words[int(chances.argmax())]              # greedy
    if token == "<end>":
        reason = "stop"
        break
    text.append(token)
print(text, reason)    # ['cloudy', 'cold', 'rainy', 'sunny', 'sunny'] stop
```

## What this means for speed
Choosing costs almost nothing. The expensive part is the model in the loop. It runs once **per token of the answer**. So if you want to be faster you have only three ways:

::steps Three ways to a faster answer
Fewer rounds | Ask for a short answer | the simplest way
Quicker rounds | Smaller model, fewer bits, better card | [quantization](quantization.html)
More tokens per round | Guess several tokens and check them in one go | [speculative decoding](speculative-decoding.html)
::

## The official words
| They say | It means |
| **End-of-sequence token (EOS)** | The mark with which the model says "finished" |
| **Decoding strategy** | The rule for choosing the next token |
| **Autoregressive generation** | Each token is made from all tokens before it |
| **Stop sequence** | A text of your choice. When it appears, the answer ends |

!! The model gives scores for all tokens. A separate step, the decoding, chooses one of them.
!! Greedy takes the best token, sampling draws by chance, beam search keeps several drafts.
!! Generation ends with the end token, a stop text or the token limit. The finish reason tells you which one.

?? What are logits?
The raw scores of the model for every token of the vocabulary, before softmax.
?? Why can a model not write all words of an answer at the same time?
Each token depends on the tokens before it, so the next one can only be calculated when the last one is known.
?? Why do chat programs not use beam search?
It costs several times the work, and the most likely sentence is often flat and repeats itself.
?? What does the finish reason "length" mean?
The answer was cut off because the token limit was reached.
?? How many times does the model run for an answer with 300 tokens?
300 times, once per token (without speculative decoding).
