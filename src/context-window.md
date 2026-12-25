title: Context window: what the model can see right now
sum: Rules, tools, documents, the chat so far and the answer share one limited space. How to divide it, what to leave out, in which order to write it, and what to do when a chat gets too long.
words: context window context engineering token budget conversation history sliding window summarization compaction pinned facts lost in the middle context rot prompt structure xml tags long-term memory chat history truncation
---
A model has two kinds of knowledge. What it learned in training lies in the weights. Everything else must stand in the text of this one request: your rules, the documents, the chat so far, the question. This space is limited and is called the **context window**. The art of filling it well is called **context engineering**.

> ex: A desk, not a library|You solve a tax problem at a small desk. The library next door has everything, but only the papers on the desk help you now. Too few papers, and something is missing. Too many, and you search for ages and overlook the important line.

::mem One request in a window of 32,000 tokens
unit: thousand tokens
max: 32
bar Shop assistant :: 1.5 rules:cool; 2.5 tools:cool; 6 documents:warm; 9 chat so far:new; 0.5 question:hot; 4 room for the answer:ok; 8.5 free:gap
::

The small red piece is the question itself. And note the green one: question and answer share the window. If you fill it to the edge, the answer is cut off.

::stack What stands in the window?
cols: Part | Changes | Typical size
{tcp} Rules: role, tone, limits | almost never | 500 to 3,000 tokens
{tcp} List of [tools](tools-agents.html) | rarely | 100 to 500 per tool
{warm} Documents from a [search](rag.html) | with each question | 2,000 to 10,000
{app} The chat so far | grows with each message | 0 to very much
{hot} The question | always new | 10 to 500
{good} Room for the answer | you choose the limit | 500 to 4,000, more for [thinking](reasoning-models.html)
::

## Models read a million tokens. So why care?
Many models of 2026 accept 200,000 to a million tokens. Three things still speak for a small, clean context.

**1. Time and money.** Every token must be read and its [KV cache](kv-cache-size.html) must be stored:

::bars Reading time for one request (Llama 3.1 8B on an H100, calculated)
2,000 tokens | 0.06 s | 0.06 | good
20,000 tokens | 0.8 s | 0.82 | warm
100,000 tokens | 8.3 s, and 13 GB of cache | 8.3 | hot
::

**2. Attention gets thinner.** A test of 18 models in 2025 ("Context Rot") showed that all of them become less reliable when the input grows, even in simple tasks. Texts that look similar to the right place but are wrong confuse them most.

**3. The middle is weak.** What stands [in the middle of a long text](long-context.html) is overlooked more often than the beginning and the end.

So the rule is: **as much as needed, as little as possible.**

## Five steps to a good context
::steps From a question to the text for the model
What does the model need for this question? | rules, facts, the last messages | think first
Collect | search, database, tool results | too much is fine here
Choose | relevant, fresh, not twice | keep the best few
Arrange | fixed parts first, important parts near the end | saves money
Mark | headings or tags around every part | no mixing up
::

### Arrange: two rules that fit together
The server can [reuse the beginning](prefix-caching.html) of a text if it is exactly the same as last time. So everything that stays the same goes to the front. And the question with the most important document goes to the end, where the model looks closely.

::cells The same parts, in a bad and a good order
row Bad: date 09.41 h:hot, rules:hot, tools:hot, chat:hot, documents:hot, question:hot
row Good: rules:ok, tools:ok, chat:ok, date 09.41 h:hot, documents:hot, question:hot
note: Green parts come from the prefix cache. In the first row the time changes everything behind it.
::

### Mark: say what is what
Without borders the model may take a line of a document for an order from you. Tags are simple and work with all models:

::note A clean request for the shop assistant
<rules> You help customers of a shoe shop. ... </rules> || what always holds
<document name="returns"> 30 days, unworn ... </document> || facts, with a name to quote
<customer> Anna, order 5120, bought 40 days ago </customer> || data about this case
<question> Can I still send them back? </question> || the task, at the end
::

## When the chat gets too long
The model [remembers nothing](training-or-inference.html). Your app sends the whole chat again with every message, and it grows and grows. Three ways to keep it short:

::cells Eight old messages, three ways to save room
row Everything: 1, 2, 3, 4, 5, 6, 7, 8
row Sliding window: :gap, :gap, :gap, :gap, :gap, 6:ok, 7:ok, 8:ok
row Summary: 1 to 5:warm, 6:ok, 7:ok, 8:ok
row Summary and pins: pins:hot, 1 to 5:warm, 6:ok, 7:ok, 8:ok
note: Yellow: a short summary. Red: facts kept word by word.
::

- **Sliding window**: keep only the last messages. Simple, but "my name is Anna" from the start is gone.
- **Summary**: a small, cheap model writes the old part in a few lines. Details get lost, and it costs a call.
- **Pins**: names, numbers, decisions and prohibitions are kept word by word, outside of the summary.

The third mixture is the usual one. Studies of 2026 show what summaries lose first: not the goal, but the **limits** ("do not touch this file"). So pin them.

In a long job of an [agent](tools-agents.html) this is called **compaction**. It runs when the window is, say, 70% full:

::curve The size of the context in a long job
x: steps of the agent
y: thousand tokens
xr: 0, 24
yr: 0, 130
xt: 0=0, 6=6, 12=12, 18=18, 24=24
yt: 0=0, 32=32, 64=64, 96=96, 128=128 (full)
line without [hot]: 0 4, 24 124
line with compaction [good]: 0 4, 11.9 63.5, 12 14, 21.9 63.5, 22 14, 24 24
mark 12 14 l: summary
mark 22 14 l: summary
::

Often it is enough to throw away old **results of tools**, such as a long web page of ten steps ago. That is quick, costs no call, and loses little.

## Code: fill a budget
```python
def build(parts, limit, answer_room):
    """parts: (name, tokens, importance); higher importance is kept first"""
    left, chosen = limit - answer_room, []
    for name, tokens, _ in sorted(parts, key=lambda p: -p[2]):
        if tokens <= left:
            chosen.append(name)
            left -= tokens
    order = [p[0] for p in parts if p[0] in chosen]      # keep the original order
    return order, left

parts = [("rules", 1500, 10), ("tools", 2500, 9), ("chat 1 to 20", 9000, 2),
         ("summary", 400, 6), ("chat 21 to 26", 2200, 8),
         ("document A", 1800, 7), ("document B", 2100, 5), ("document C", 1900, 3),
         ("question", 60, 10)]
print(build(parts, limit=16_000, answer_room=4_000))
# (['rules', 'tools', 'summary', 'chat 21 to 26', 'document A', 'document B', 'question'], 1440)
```

The answer room is taken away **first**. Then the parts go in by importance, and the rest stays outside.

## Memory for longer than one chat
::seq How an assistant "remembers" you next week
You | App | Model
0>1: I am allergic to nuts
1>2: chat + "note important facts"
2>1: note: allergic to nuts
1!: saves it in a database
--- one week later
0>1: a recipe for a cake?
1>2: note + question
2+>1: a cake without nuts
::

The memory is a normal database. The clever part is to choose which notes belong into this request.

::stack Typical mistakes
cols: Mistake | Better
{hot} Send everything, just to be sure | search, sort, keep the best
{hot} Two documents that contradict each other | give dates, take only the newest
{hot} An early error stays in the chat and is repeated | start fresh with a clean summary
{hot} The answer stops in the middle of a word | reserve room for the answer
::

> tip: Say it like this in an interview|"The context window is a budget shared by instructions, tools, retrieved documents, history and the output. I reserve the output first, put stable parts at the front for prefix caching and the question at the end. History gets a sliding window plus a running summary, with pinned facts. More context is not better: it costs prefill time and KV memory, and accuracy falls with noise. So I retrieve and select instead of stuffing."

## The official words
| They say | It means |
| **Truncation** | The oldest part is cut off |
| **Compaction (summarization)** | The old part is replaced by a short summary |
| **Multi-turn conversation** | A chat with several questions and answers |

!! The window holds input **and** output. Reserve the room for the answer first.
!! Fixed parts to the front for the prefix cache, the question to the end where the model looks closely.
!! For long chats: last messages word by word, older ones as a summary, important facts pinned.

?? Why does a chat become slower and more expensive with each message?
The app sends the whole history again each time, so there is more and more to read. Prefix caching helps, but the memory still fills.
?? A window has 1 million tokens. Why not put all documents in?
It costs seconds and much memory per request, and the model finds the right place less reliably.
?? What is the weakness of a sliding window?
Everything from the beginning is lost, also names, wishes and prohibitions. Pin such facts.
?? Why should the current time not stand at the very beginning?
It changes with each request, so nothing behind it can be reused from the prefix cache.
?? Where is long-term memory stored?
In a normal database of the app. Suitable notes are put into the prompt.
