title: Training or inference?
sum: A model has two lives. First it learns, once, for months. Then it answers, every second, for years. Almost everything that you do differently in the two follows from one picture.
words: training vs inference difference forward pass backward pass gradients optimizer pretraining serving gpu hours cost latency throughput learning using model
---
People say "running a model" and mean one of two very different jobs. **Training** is making the model: its numbers change until it can guess well. **Inference** is using the finished model: the numbers stay as they are, and only answers come out. This course explains both, but most of it is about inference.

> ex: Writing a cookbook, cooking from it|One team tries recipes for a year, throws most away and writes the good ones down. That is training. After that, thousands of kitchens open the same book every evening and cook from it. That is inference. Nobody changes the book while cooking.

## Forward, and forward plus back
When text runs through the model from the first to the last block, this is a **forward pass**. Inference needs only that. Training also has to find out how each number should change, and for this it goes back the whole way: the **backward pass**.

::flow Inference: one way only
Question:c@0,0 | The model, numbers fixed:s@1,0 | Next token:ok@2,0
Question > The model, numbers fixed
The model, numbers fixed > Next token
::

::flow Training: forward, compare, back, change
Text with the next word hidden:c@0,0 | The model:hl@1,0 | Guess:s@2,0
Change every number a little:w@0,1 | Who was guilty?:s@1,1 | Compare with the real word:p@2,1
Text with the next word hidden > The model
The model > Guess
Guess > Compare with the real word
Compare with the real word => Who was guilty?: backward
Who was guilty? => Change every number a little
::

The details come later: [loss](next-token-loss.html) and [gradient descent](gradient-descent.html).

## Side by side
::stack Two jobs with different worries
cols: | Training | Inference
{plain} How often | Once, or a few times | Every time somebody asks
{plain} Work per text | Forward and backward, about 3 times the work of forward alone | Forward only, but once for **each new token**
{plain} Input | Huge blocks of text, known in advance | Short and long questions at any moment
{plain} What counts | Finish as early as possible | Quick for each person, cheap for all
{plain} Usual number format | 16 bit, partly 32 bit | 16, 8 or 4 bit
{plain} If one machine dies | Go back to the last saved state | Send the question to another machine
::

The third line matters most in this course. In training the batches are perfect: always full, always the same length. In inference people come whenever they want, with a short question or a whole book. Keeping the cards busy anyway is the art of [batching](batching.html).

## Why training needs so much more memory
For inference you keep the weights and a little working memory. For training you must keep, for **every** weight, also its direction of change and the notes of the optimizer (the program that decides how far to move).

::mem The same 8 billion parameters: memory without the text itself
unit: GB
max: 130
bar Inference in 16 bit: 2 bytes per parameter :: 16 weights:ok
bar Full training with the Adam optimizer: 16 bytes per parameter :: 16 weights:cool; 16 gradients:warm; 32 exact copy:new; 64 notes of the optimizer:hot
line 80: one H100
::

So a model that answers easily on one card needs several cards if you want to train all of it. Tricks against this: [LoRA](lora.html) and [splitting the memory over many cards](zero-fsdp.html).

## What does it cost?
Meta published how long it trained the Llama 3.1 family. The unit is the **GPU hour**: one graphics card working for one hour.

::bars GPU hours for training (H100 cards)
Llama 3.1 8B | 1.46 million | 1.46 | good
Llama 3.1 70B | 7.0 million | 7
Llama 3.1 405B | 30.84 million | 30.84 | hot
::

A huge number. But it is paid **once**. Inference is a small cost, paid again and again. Say a popular app answers with 2,000 cards, day and night. That is 2,000 × 730 hours, or 1.46 million GPU hours per month.

::plot After five months, answering has cost more than training (70B example, 2,000 cards)
x: months after the start
y: million GPU hours
xt: 0=0, 3=3, 6=6, 9=9, 12=12
yt: 0=0, 5=5, 10=10, 15=15
line Training, once [dim]: 0 7, 12 7
line Inference [hot]: 0 0, 12 17.5
mark 4.8 7 br: from here on inference is the larger bill
::

> tip: Why so many jobs are about inference|A few dozen companies train large models from zero. Thousands of companies run them. If answering gets twice as cheap, the bill of each day is halved. That is why interviewers ask so much about the [KV cache](kv-cache.html), batching and quantization.

## Between the two: a little more training
You rarely start from zero. You take a finished model and train it a bit more on your own examples. This is **fine-tuning**. It is training too, only thousands of times smaller.

::steps The life of one model
Pre-training | Read trillions of tokens, learn language and facts | months, thousands of cards
Post-training | Learn to answer, to be polite, to think | days to weeks
Perhaps fine-tuning | Learn the style or the task of one company | hours, 1 to 8 cards
Make it small | Quantize it, so that it fits and runs quicker | minutes to hours
Inference | Answer questions, day and night | for years
::

## Do the numbers ever change while it answers?
No. That surprises many people. The model does not learn from your chat. If it "remembers" your name later in the same chat, then only because the app sent the whole chat again. If an app remembers you next week, it has saved a note in a normal database and puts it into the question.

::seq Where the memory really is
You | App | Model
0>1: My name is Anna
1>2: rules + "My name is Anna"
2>1: Hello Anna!
2!: forgets everything
0>1: What is my name?
1>2: rules + the whole chat so far + new question
2+>1: Anna
::

## The official words
| They say | It means |
| **Pretraining** | The first long training, on huge amounts of text |
| **Serving** | Running a finished model for many users |
| **Latency, throughput** | How long one user waits, and how much is done per second for all |
| **Online inference, offline inference** | Somebody is waiting for the answer, or a long list is worked off |

!! Training is a forward and a backward pass that changes the weights. Inference is a forward pass per token with fixed weights.
!! Full training with Adam needs about 16 bytes per parameter in mixed precision, inference in BF16 needs 2 plus the KV cache.
!! Training is paid once, inference on every request. For a popular product inference soon becomes the larger bill.

?? Why does training need the backward pass?
To find out for every weight in which direction it must change so that the guess gets better.
?? A 7B model runs on one card with 24 GB. Can you also train all of it there?
Not in the normal way. At about 16 bytes per parameter it needs around 112 GB. With LoRA or QLoRA it works, because only a small extra part is trained.
?? Does a model learn from the questions you ask?
Not while it answers. The company may collect chats and use them in a later training run, if its rules allow it.
?? What is a GPU hour?
One graphics card working for one hour. 1,000 cards for 10 hours are 10,000 GPU hours.
?? Why is it harder to keep cards busy in inference than in training?
In training all texts are known and cut to the same length. In inference requests come at random times and with very different lengths.
