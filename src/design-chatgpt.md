title: Design ChatGPT: the chat application around the model
sum: Fifty million people, eight questions a day. How answers survive a lost connection, how chats are stored as trees, what goes into each prompt, how free and paying people share the cards, and what to do when a machine dies in the middle of a sentence.
words: design chatgpt system design interview chat assistant streaming reconnect resume stream sse last event id conversation tree branch regenerate edit message context budget summary plans rate limit free paid model tiers thinking file upload title generation orchestrator stream buffer
---
[The last design](design-serving.html) was a platform for programmers. Now you build what normal people see: a chat. New are the **state** (long conversations that must never get lost), bad mobile connections, and people with and without a paid plan. The cards and the engine we take from the last page.

> ex: The kitchen window|In a good restaurant the cook does not carry the plate to you. The cook puts it on the counter with a number and goes on cooking. If your waiter falls ill, another waiter reads the number and brings the plate. Cooking and serving are two separate jobs. This is the most important idea of this design.

## 1. What should it do?
::stack Agree on this first
cols: What | How well
{plain} Ask and see the answer word by word | first word: 95% within 1 second
{plain} Continue old chats, change a question, "try again" | nothing that was answered may be lost
{plain} Upload files | up to 100 MB, ready within seconds
{plain} Fast, large and thinking models | free people get less of the expensive ones
{plain} Safe answers | bad questions and answers are [stopped](guardrails.html)
::

Leave out: voice, pictures, web search, memory over all chats.

## 2. How big is it?
::note Our assumptions
50 million people × 8 messages || 400 million messages per day
÷ 86,400 × 2.5 || 11,600 per second in the busy hours
× 3,000 tokens in, 350 out || 35 million in and 4 million out per second
11,600 × 9.3 seconds || about 108,000 open answers at the same time
400 million × 2 KB of text || 800 GB per day, 290 TB per year
::

One number surprises most people. A [thinking model](reasoning-models.html) writes perhaps 5,000 tokens for one answer, most of them hidden:

::bars Tokens written for 100 messages
90 normal answers × 350 | 31,500 | 31.5 | cool
10 answers with thinking × 5,000 | 50,000 | 50 | hot
::

So one tenth of the messages causes more than half of the writing. That is why these models need limits of their own.

## 3. The drawing
::flow Three jobs, three boxes: talk to the browser, conduct, calculate
Browser:c@0,0 | Chat service:s@1,0 | Stream buffer:q@2,0
Limits:cache@0,1 | Conductor:hl@1,1 | Model servers:s@2,1
Files:st@0,2 | Chats:db@1,2 | Small model:x@2,2
Browser <> Chat service
Chat service > Conductor
Limits <> Conductor
Conductor <> Chats
Conductor > Model servers: prompt
Model servers > Stream buffer: pieces
Stream buffer > Chat service: pieces
Files > Conductor
Conductor ~> Small model: title, summary
::

::steps One message on its way
Save the question first | if something breaks later, nobody must type it again
Check the limits | is this model still allowed today? Else take a smaller one
Load the chat and build the prompt | rules, summary, last messages, files
Start the model | through the [gateway](gateway.html), to the copy that knows this chat
Pieces go into the buffer | and from there to the browser
Save the answer, count the tokens | then a small model writes a title for the list on the left
::

## 4. The answer must survive a lost line
Many simple programs create the answer **inside** the web request. If Ben's phone goes into a tunnel, the request ends and the answer is gone, although the card has already worked for it. So we separate writing and showing. The model writes numbered pieces into a buffer. The browser reads from there and remembers the last number:

```python
class StreamBuffer:
    """Keeps the numbered pieces of one answer for some minutes."""
    def __init__(self):
        self.pieces = []

    def add(self, text):
        self.pieces.append(text)

    def after(self, last_seen):                      # what this reader has not got yet
        return list(enumerate(self.pieces))[last_seen + 1:]

answer = StreamBuffer()
for piece in ["The ", "soup ", "burned "]:
    answer.add(piece)
print(answer.after(-1)[:2])      # [(0, 'The '), (1, 'soup ')]     Ben has seen number 1
answer.add("because ")                               # tunnel: the model simply goes on
answer.add("Ben ")
print(answer.after(1))           # [(2, 'burned '), (3, 'because '), (4, 'Ben ')]
```

::seq Through the tunnel
Phone | Chat service | Buffer | Model
3>2: pieces 0 and 1
2>1: 0 and 1
1>0: 0 and 1
0x>1: tunnel
3>2: pieces 2, 3, 4
0>1: I am back, my last one was 1
1>2: after 1, please
2>1: 2, 3, 4
1+>0: 2, 3, 4
::

It does not matter which chat server answers, because the state lies in the buffer. In practice this is a store in memory such as Redis, and the pieces live for some minutes. And if Ben presses **stop**, that is different: then the model really [stops](streaming.html).

## 5. A chat is a tree
Ben changes his second question and sends it again. The old answer should still be there, with small arrows to go back. So a chat is not a list. Each message knows the one **before** it:

::tree Nothing is deleted. Red: the way that Ben sees now
Question 1: a name for my cat?*
  Answer 1: Luna, Milo, Coco*
    Question 2: something funny?
      Answer 2: Sir Naps
    Question 2, changed: something short?*
      Answer 2, new: Bo, Pip, Ivo*
::

```python
before = {"q1": None, "a1": "q1", "q2": "a1", "a2": "q2", "q2b": "a1", "a2b": "q2b"}

def way(message):                                    # from the last message back to the first
    result = []
    while message:
        result.append(message)
        message = before[message]
    return result[::-1]

print(way("a2"))        # ['q1', 'a1', 'q2', 'a2']
print(way("a2b"))       # ['q1', 'a1', 'q2b', 'a2b']
```

::tables Two tables, each cut by the question that is asked most
[chats, cut by person] person, chat, title, last used
ben, c7, Cat names, today 18:04
ben, c5, Soup recipe, yesterday
op one line of "chats" has many lines in "messages"
[messages, cut by chat] chat, message, before, state
c7, q2b, a1, complete
c7, a2b, q2b, being written !hot
::

"Show my chats" and "show this chat" each read only one part of the store. A store such as Cassandra or DynamoDB fits well, because there are very many small writes and no search across chats.

## 6. What goes into the prompt?
The model remembers nothing, so the chat is sent again with each message. After 300 messages that would be a book. So there is a budget, and the order is not free:

::mem A prompt with a budget of 8,000 tokens
unit: tokens
max: 8000
bar Prompt :: 1500 rules, tools:cool; 700 summary:warm; 4200 the last messages:ok; 600 file:new; 1000 answer:gap
::

What never changes stands in front, so that the [prefix cache](prefix-caching.html) works. The summary of the old part is written by a small model in the background, and only from time to time, because each new summary makes the stored calculation after it useless. More in [the context window](context-window.html).

**Files** go from the browser directly into a file store, not through the chat service. A worker takes out the text. A short text goes into the prompt, a long one is [searched](rag.html).

## 7. Who gets how much?
::stack Limits that people understand (example)
cols: Model | Free plan | Paid plan
{good} Fast | 40 messages a day | nearly no limit
{warm} Large | 5 a day, then the fast one | 100 a day
{hot} Thinking | 1 a day | 30 a day
::

People count messages, but inside you also count tokens. If a pool is full, go down in steps: shorter waiting line for free people, then the fast model instead of the large one, then an honest "please try again in a minute". Nobody should look at an empty page.

## 8. When something breaks
::stack Expect these questions
cols: What happens | What we do
{plain} The line to the browser is cut | buffer, see above
{plain} A chat server dies | the browser connects to another one, the model never noticed
{plain} A model server dies in the middle | another copy of the **same** model reads the question and the half answer, and goes on from there
{plain} The store of the chats is slow | the answer still streams, saving is repeated from the buffer
{plain} The new model is worse | [evaluation](evaluation.html) before, 1% of the people first, a way back
::

> tip: Say it like this in an interview|"I decouple generation from delivery. An orchestrator saves the user message, checks the quota, builds the prompt and starts the generation. Tokens go into a short-lived log with sequence numbers, and any chat server can resume the stream from the last event id. Conversations are trees with parent pointers, partitioned by conversation. The prompt has a token budget with a stable prefix, a rolling summary and the latest turns. Each model tier has its own pool and quota, with fallback to the smaller model."

## The official words
| They say | It means |
| **Server-sent events (SSE)** | One open connection on which the pieces arrive |
| **Decoupling** | Writing and showing do not wait for each other |
| **Regenerate** | "Try again": it makes a new branch of the tree |
| **Partition key** | The value by which a table is cut. Here it is the chat |
| **Graceful degradation** | The large model is full, so the fast one answers |

!! Writing the answer and showing the answer are two jobs. Between them lies a buffer with numbered pieces.
!! A chat is a tree: each message points to the one before it, so changes and new tries delete nothing.
!! One tenth of the messages with thinking can cause more than half of all written tokens. Limit models one by one.

?? Why is the question saved before the model starts?
If anything breaks later, the user does not have to type it again, and the answer can be created again.
?? The phone was in a tunnel for ten seconds. How does it get the missing words?
It sends the number of the last piece it has seen, and any chat server reads the rest from the buffer.
?? Why not write a new summary of the chat for every message?
Each change of the summary makes the stored calculation after it useless, so reading becomes slow and expensive.
?? How can another copy continue a half answer?
It is the same model. It reads the question and the words written so far, and then it writes the next token.
?? By which key do you cut the table of messages?
By the chat, because nearly every question to the store is "give me this chat".
