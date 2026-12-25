title: What happens when you press Enter
sum: The journey of one question: from your browser through the servers to the graphics card, and back to your screen word by word.
words: end to end request path chat what happens when you type message chatgpt request journey tokenizer queue scheduler gpu streaming system prompt history context stateless
---
You type "Give me three names for a cat" and press Enter. After half a second the first word appears, then the rest runs onto the screen. This page follows your question on its whole way. Every stop has its own lesson later. Here you get the big picture.

> ex: A restaurant|You order at the table. The waiter writes the order in the kitchen's own short words. It hangs in a row with other orders. One cook reads it (that takes a moment), then puts one plate after the other on the counter. The waiter brings each plate at once and does not wait for the whole meal.

## The whole journey
::flow The stops on the way. The graphics card (GPU) does the heavy work
Browser:c@0,0 | Front door:lb@1,0 | Chat service:s@2,0
Chat history:db@2,1 | Tokenizer:s@1,1 | Waiting line:q@0,1
GPU with the model:hl@0,2 | Pick a token:s@1,2 | Back into text:s@2,2
Browser > Front door
Front door > Chat service
Chat service <> Chat history
Chat service > Tokenizer
Tokenizer > Waiting line
Waiting line > GPU with the model
GPU with the model > Pick a token
Pick a token > Back into text
::

::steps What each stop does
Front door | Who are you? Did you ask too often today? Is a server free? | about 1 ms
Chat service | Puts your question together with the earlier messages and the house rules | a few ms
Tokenizer | Cuts the text into tokens, each one a number | about 1 ms
Waiting line | Waits until the graphics card has room | 0 ms to seconds
GPU, first phase | Reads the whole question in one go | 50 to 500 ms
GPU, second phase | Writes one token, then the next, then the next | 10 to 50 ms each
Back into text | Token numbers become letters and go to your screen | below 1 ms
::

These times are typical sizes, not a promise. They depend on the model, the card and how busy it is.

## What is really sent
You typed one line. The model gets much more. The chat service sends a list of messages, and each message has a **role**.

::note The request, line by line
"model": "some-model" || Which model should answer
{"role": "system", "content": "You are a helpful assistant."} || The house rules. You never see them, but they are read every time
{"role": "user", "content": "I just got a cat."} || Your first message
{"role": "assistant", "content": "How nice! ..."} || What the model answered then
{"role": "user", "content": "Give me three names for a cat"} || Your new question
"max_tokens": 300, "temperature": 0.7, "stream": true || How long, how free, and: send it piece by piece
::

### The model remembers nothing
After the answer the model has forgotten you. So the whole chat is sent again **every time**. The longer the chat, the more there is to read.

::cells What the model gets to read in round 1, 2 and 3 of the same chat
row Round 1: rules:dim, question 1:cool
row Round 2: rules:dim, question 1:dim, answer 1:dim, question 2:cool
row Round 3: rules:dim, question 1:dim, answer 1:dim, question 2:dim, answer 2:dim, question 3:cool
note: Only the coloured part is new. Clever servers keep the calculated rest: see prefix caching
::

The amount of text that fits is limited. This limit is the [context window](context-window.html).

## Text becomes tokens
::tokens Your line, cut into tokens with their numbers (GPT-4o)
row Tokens: Give| me| three| names| for| a| cat
ids: 50117, 668, 3407, 8747, 395, 261, 9059
::

From here on there are no letters any more, only numbers.

## On the graphics card: read once, write many times
A **GPU** (graphics card) can do trillions of multiplications per second. It works in two phases that feel very different:

::lanes One answer of 50 tokens on the card (example times)
x: 0, 200 ms, 400 ms, 600 ms, 800 ms, 1 s, 1.2 s
lane Wait :: 0-0.5 line:warm
lane Read :: 0.5-1.5 whole question at once:cool
lane Write :: 1.5-6 token, token, token ... 50 times, about 18 ms each:ok
mark 1.5: first word on the screen
::

- **Prefill**: all tokens of the question go through the model together. At its end the first new token is known.
- **Decode**: every further token needs one more trip through the whole model.

Everything in the [inference part](prefill-decode.html) of this course is about making these two phases quick and cheap.

## Back to your screen
The server does not wait for the end. It sends each token as soon as it has one, over one open connection. This is called **streaming**.

::seq The answer comes in small pieces
Your browser | Server | GPU
0>1: question
1>2: 180 tokens
2: reads all 180 tokens
2+>1: token 1
1+>0: "Max" || on the screen after about 0.3 s
2>1: token 2
1>0: ","
2>1: token 3
1>0: " Luna"
2>1: end token || "I am finished"
1>0: done
::

The model itself says when it is finished: it writes a special **end token** that you never see. Otherwise the length limit stops it.

## Which part takes the time?
::bars A short question with a 500 token answer at 18 ms per token
Network and services | 0.05 s | 0.05
Waiting line | 0.1 s | 0.1
Reading the question | 0.2 s | 0.2
Writing 500 tokens | 9 s | 9 | hot
::

So a long answer costs far more time than a long question of the same length. That is why "answer briefly" makes a chat feel quick, and why so much work goes into the second phase.

> tip: Three numbers people measure|How long until the **first** token (TTFT), how long **between** two tokens (TPOT), and how many tokens per second for **all** users together. More: [the measures](latency-measures.html). And if a word is missing later, look at the page with [thirty words](words-to-know.html).

## The official words
| They say | It means |
| **Time to first token (TTFT)** | From pressing Enter to the first word |
| **Scheduler** | The part that decides which request may use the card next |
| **Server-sent events (SSE)** | One open connection on which the server sends piece after piece |

!! A chat request is stateless for the model: the whole conversation is tokenized and sent again each time.
!! On the GPU there are two phases. Prefill reads the prompt in parallel, decode writes one token per pass.
!! Tokens are streamed as they are made, so the user mostly feels the time to the first token.

?? Why is a long chat slower to start than a fresh one?
The whole history is sent and read again. More tokens in the prompt mean a longer prefill, unless the server kept the earlier work.
?? What does the tokenizer do?
It cuts text into tokens and gives each one its number. At the end it turns numbers back into text.
?? How does the model know that the answer is complete?
It produces a special end token. If it does not, the length limit (max tokens) stops it.
?? An answer has 400 tokens at 20 ms each, and the first token came after 0.5 s. How long did it take?
0.5 s for the first, then 399 × 20 ms, about 8 s. Together about 8.5 seconds.
?? Who remembers what you said five minutes ago?
The chat service, in its database. The model itself keeps nothing between two requests.
