title: Streaming: why the answer comes word by word
sum: An answer takes ten seconds, but you start reading after half a second. How the words travel to the browser, what can break on the way, and what happens when somebody presses stop.
words: streaming sse server-sent events websocket delta chunks time to first token proxy buffering cancel disconnect partial json utf-8 voice latency webhook polling job queue
---
A model writes [one token per step](next-token.html). A long answer needs 10 or 20 seconds. If you wait until it is complete, the user looks at an empty page and leaves. So the server sends every piece as soon as it exists. That is **streaming**.

> ex: Dinner in courses|A kitchen needs an hour for a menu with five courses. Nobody wants to wait an hour and then get everything at once. The soup comes after ten minutes. The kitchen is not faster, but the evening is much better.

## What the user feels
::lanes The same answer with 500 tokens, without and with streaming
x: 0, 2 s, 4 s, 6 s, 8 s, 10 s
lane All at once :: 0-5 empty page:hot; 5-5.6 text:ok
lane Streaming :: 0-0.5 wait:warm; 0.5-5 the text grows while you read:ok
::

The total time is the same. But the **time to first token** (TTFT) falls from 10 seconds to a fraction of a second. People read about 4 words per second, which is 5 to 6 tokens. So from about 10 tokens per second on, the text is faster than the reader.

## How the pieces travel
The usual way is **server-sent events** (SSE). It is a normal web request whose answer does not end. The server keeps the line open and writes small blocks of text into it.

::note What really goes over the line (the format of OpenAI, which most servers copy)
POST /v1/chat/completions {"stream": true, ...} || the normal request, with one switch
Content-Type: text/event-stream || "this answer comes in pieces"
data: {"choices":[{"delta":{"content":"The"}}]} || first piece. **delta** means: only what is new
data: {"choices":[{"delta":{"content":" soup"}}]} || next piece
data: {"choices":[{"delta":{},"finish_reason":"stop"}]} || finished, and why
data: [DONE] || the line is closed
::

::stack SSE or WebSocket?
cols: | Server-sent events | WebSocket
{plain} Direction | only from the server to you | both ways at any time
{plain} Built on | normal HTTP, works nearly everywhere | a separate connection after a handshake
{good} Use it for | chat with text | voice, common work on one page, games
::

## Six things between model and screen
::flow The way of one word
Model:hl@0,0 | Tokenizer, backwards:s@1,0 | Buffer:w@2,0
Browser:c@0,1 | Proxy:x@1,1 | App server:s@2,1
Model > Tokenizer, backwards: token number
Tokenizer, backwards > Buffer: text
Buffer > App server: safe pieces
App server > Proxy: SSE
Proxy > Browser
::

**Half characters.** A smiley can be [several tokens](bpe.html). One token alone is no valid character. The buffer waits until the character is complete.

**Stop texts.** If you stop at "END", the server may not show an "E" too early. It holds it back until it is clear what follows.

::cells The buffer waits for the rest of a smiley
row Tokens so far: good:ok, 240 159:hot
row Shown: good:ok, :gap
row One token later: good:ok, 240 159 153 130:ok
row Shown now: good:ok, 🙂:ok
::

**A proxy that collects.** Many web servers in the middle save up an answer to send it in one go. Then the streaming works on your laptop, but not in production. You must switch off this buffering (in nginx: `proxy_buffering off`).

**Quiet lines are cut.** If nothing comes for 60 seconds, some load balancers close the line. Send a small sign of life every few seconds, for example an empty comment line.

**Half JSON.** A [tool call](tools-agents.html) comes in pieces too: first `{"ci`, then `ty": "Ro`. No program can read that. Collect the pieces until the call is complete, or use a reader that closes open brackets by itself to show a first look.

**Errors in the middle.** The status "200 OK" was sent long ago. If the model fails now, you can only send an error **as an event**. Your program must be able to read it.

## Stop means stop
A user closes the page after 50 tokens. If nobody tells the model, it goes on writing 950 tokens for nobody. That is money for nothing.

::seq Stopping saves real work
Browser | App server | Model server
0>1: question
1>2: question, stream
2>1: 50 tokens
1>0: 50 tokens
0x>1: page closed
1!: notices the closed line
1=>2: cancel this request
2+: place is free for others
::

But a lost line is not always a wish to stop. A phone in a tunnel loses the line too. Good apps let the answer finish, save the pieces with numbers, and send the missing ones when the phone is back.

## When it takes minutes
Some jobs run very long: a research agent, a video, a thousand documents. Do not keep a line open for that. Take the job, give back a number, and let the user come back.

::steps Long jobs without an open line
Take the job | Answer at once with a job number | 202 Accepted
Work in the background | A queue and workers | minutes or hours
Tell the result | The app asks from time to time, or gets a call to its own address (webhook) | done
::

## Voice is the hardest case
In a talk people answer each other within about a quarter of a second. After one second of silence it feels strange. A voice assistant has several stations in this time:

::bars Where the time goes from "you stop speaking" to "you hear something" (example)
Notice that you have finished | 300 ms | 300 | hot
Speech to text | 100 ms | 100
Model: first tokens | 250 ms | 250
Text to speech: first sound | 150 ms | 150
Together | 800 ms | 800
::

All stations stream: the voice starts with the first half sentence, while the model still writes the second one. And if the user speaks in between, everything is stopped at once. Newer models hear and speak directly, without text in between.

## The official words
| They say | It means |
| **Chunk** | One sent piece of the answer |
| **Polling** | Asking again and again: is there something new? |
| **Client disconnect** | The user has closed the page, so the server should stop the model |
| **Partial UTF-8 character** | A piece can end in the middle of a character. Wait for the rest |
| **Backpressure** | The reader is slower than the writer, so the writer must wait |

!! Streaming does not make the answer faster, it lets the user start reading after the first token.
!! Text chats usually use server-sent events: one HTTP answer that stays open and carries small deltas.
!! When the user stops, the request must be cancelled down to the GPU, otherwise you pay for tokens nobody reads.

?? What does streaming improve, and what not?
The time to the first word gets much shorter. The total time stays the same.
?? Streaming works on your laptop, but in production everything comes at once. What do you check?
A proxy or load balancer in the middle that collects the answer before it sends it on.
?? Why must a server sometimes hold back a token?
It may be only a part of a character, or the beginning of a stop text.
?? When is a WebSocket better than SSE?
When both sides must send at any time, for example with voice.
?? How do you report an error after half of the answer?
As an event in the stream, because the status 200 has already been sent.
