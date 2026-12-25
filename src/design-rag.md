title: Design a RAG assistant for company documents
sum: Twenty million files, one hundred thousand people, and nobody may read what is not meant for them. Two pipelines, rights inside the search, fresh answers within minutes, the time budget, and how you prove that it is good.
words: design rag system enterprise search knowledge assistant ingestion pipeline chunking embedding permissions access control acl freshness incremental update deletes hybrid search reranker citations evaluation latency budget system design interview documents
---
"Build an assistant that answers questions about all documents of our company." It is the most common design question about **using** language models. [How RAG works](rag.html) you know already. Now it must work for a hundred thousand people, stay fresh, and keep secrets.

> ex: The archive with a strict clerk|An archive has a million folders. You ask a question at the counter. The clerk first looks at your badge, goes only into the rooms that you may enter, brings five pages, and writes the answer with the page numbers. Every morning helpers put new pages in and throw old ones away. If the helpers sleep, even the best clerk gives old answers.

## 1. What should it do?
::stack Agree on this first
cols: What | How well
{plain} Answer from the company's files, with sources | "I do not know" is better than something invented
{plain} Respect the rights of each person | no exception, not even in a summary
{plain} Know new and changed files | within 15 minutes. Deleted ones: at once
{plain} Be quick | first word after about 1 second
{plain} Prove its quality | a number every day, not a feeling
::

## 2. How big is it?
::note Our assumptions
20 million files × 2,000 tokens || 40 billion tokens
÷ 400 tokens per piece || 100 million pieces
× 1,024 numbers with 8 bits || 102 GB of [vectors](vector-search.html), and 160 GB of text
0.5% of the files change per day || 200 million tokens to embed, minutes of one card
100,000 people × 5 questions in 8 hours || 17 per second, in busy moments about 50
::

So the index is large, but not a problem. The cards for the answers are the cost. And there the **number of pieces** in the prompt decides, because [reading is work](prefill-decode.html):

::bars H100 cards for 52 questions per second (calculated)
8B model, 5 pieces | 10 | 10 | good
8B model, 12 pieces | 19 | 19 | good
70B model, 5 pieces | 72 | 72 | warm
70B model, 12 pieces | 142 | 142 | hot
::

A good search with five right pieces saves half of the cards of a lazy search with twelve.

## 3. Two halves that never wait for each other
::flow The first half: from a file to the index (all day, in the background)
Wiki, drives, tickets:c@0,0 | Queue:q@1,0 | Read the file:s@2,0
Index:db@0,1 | Embed:hl@1,1 | Cut into pieces:s@2,1
Broken files:bad@2,2
Wiki, drives, tickets > Queue: "file changed"
Queue > Read the file
Read the file > Cut into pieces
Cut into pieces > Embed
Embed > Index: vector, text, rights
Read the file ~> Broken files
::

::flow The second half: from a question to an answer (about a second)
Question:c@0,0 | Make it complete:s@1,0 | Search:hl@2,0
Answer with sources:ok@0,1 | Model:s@1,1 | Sort again, keep 5:s@2,1
Who are you?:lb@2,2
Question > Make it complete
Make it complete > Search
Search > Sort again, keep 5: 50 pieces
Sort again, keep 5 > Model
Model > Answer with sources
Who are you? > Search: groups
::

If the first half stands still, people still get answers, only a bit old. If a hundred thousand files arrive at once, the questions do not become slower.

## 4. Stay fresh without calculating everything again
Cara changes one sentence in a file with 40 pages. It would be a waste to embed all of it again. Give each piece a **fingerprint** (a hash of its text) and compare:

```python
import hashlib

def pieces(text):
    return {hashlib.sha256(p.encode()).hexdigest()[:6]: p for p in text.split("\n\n")}

old = pieces("Holidays: 30 days per year.\n\nTravel: book 2 weeks before.\n\nLaptop: after 4 years.")
new = pieces("Holidays: 30 days per year.\n\nTravel: book 3 weeks before.\n\nLaptop: after 4 years.")

print("embed: ", [new[k] for k in new.keys() - old.keys()])   # ['Travel: book 3 weeks before.']
print("delete:", [old[k] for k in old.keys() - new.keys()])   # ['Travel: book 2 weeks before.']
print("keep:  ", len(new.keys() & old.keys()))                # 2
```

::lanes A changed file: the new piece comes before the old one goes
x: 0, 1 min, 2 min, 3 min, 4 min, 5 min
lane Old piece :: 0-3.4 can be found:dim
lane New piece :: 0-1 wait:warm; 1-2 read, cut:warm; 2-3 embed:warm; 3-5 can be found:ok
mark 3.4: old one deleted
::

> warn: Deleting is the part that people forget|A file with a wrong salary list was removed from the wiki, but its pieces are still in the index. So a delete goes first in the queue, and every night a job compares the list of the files with the list in the index.

## 5. Rights belong into the search
Each piece carries the groups that may read it. Each question carries the groups of the person. The search looks only at pieces where both fit:

::tables Ben is in "all" and "sales"
[pieces] piece, file, groups
p1, Holiday rules, all !ok
p2, Prices for partners, sales !ok
p3, Salaries 2026, hr
p4, Plan for the new shop, board
op Ben's search sees only the green ones
::

Why not search first and throw the forbidden pieces away afterwards? Because then often nothing is left:

::cells Ben may read 2% of all pieces. The search brings 50
row Filter afterwards: 49 forbidden pieces:hot, 1 left:warm
row Filter inside the search: 50 allowed pieces:ok
::

And the rule for every cache: an [answer that was stored](answer-caching.html) for one person may only be given to people with the same rights.

If a right changes, only the list of groups at the piece is changed. Nothing must be embedded again.

## 6. The time budget
::lanes From the question to the first word
x: 0, 200 ms, 400 ms, 600 ms, 800 ms
lane Small model :: 0-1.2 complete the question:cool
lane Index :: 1.2-1.4 :ok
lane Reranker :: 1.4-1.8 :warm
lane Large model :: 1.8-3.6 read 2,500 new tokens:hot; 3.6-4 write
mark 3.6: first word
::

The narrow green part is the search in both ways, by [words and by meaning](vector-search.html), about 30 ms. What costs time is every step with a model. If you must save, drop the rewriting for questions that are already complete.

## 7. How do you prove that it is good?
Collect about 200 real questions with the right piece and a good answer. Run them after each change, and measure the two halves [separately](rag.html):

::stack Four numbers on one screen
cols: Number | It answers | Bad? Then look at
{tcp} Recall at 5 | was the right piece among the five? | cutting, search, reranker
{tcp} Faithfulness | is every sentence supported by a piece? | prompt, model, too many pieces
{tcp} "I do not know" | how often, and was it right? | missing files, limit too strict
{tcp} Age of the index | how old is the oldest waiting change? | the first half of the system
::

::steps The loop that makes it better every week
A person clicks "not helpful" | the question, the pieces and the answer are stored (if allowed)
Look at 50 of them | which half failed?
Repair the most common reason | for example tables that were cut in the middle
Add the questions to the test | so the same mistake cannot come back
::

## 8. When something breaks
::stack Expect these questions
cols: What happens | What we do
{plain} The model is down | show the five pieces that were found. This is still useful
{plain} The vector search is slow | use the search by words alone for a while
{plain} Two files say different things | show both, with the date, and the newer one first
{plain} A file contains orders for the model | it is [foreign text](guardrails.html): it may inform, but never command
{plain} A scan without text | text recognition first, and a list of files that could not be read
::

> tip: Say it like this in an interview|"Two decoupled pipelines. Ingestion is event-driven: parse, chunk by structure, hash the chunks, embed only what changed, and store text, vector and access list. The query path rewrites the question, runs hybrid search with the permission filter inside the index, reranks 50 down to 5 and generates with citations. Prefill tokens dominate the cost, so good retrieval saves GPUs. I track recall at k, faithfulness and index freshness, and I degrade to plain search results if the model is down."

## The official words
| They say | It means |
| **Ingestion pipeline** | The first half: from the file to the index |
| **Access control list (ACL)** | The groups that may read a file |
| **Incremental indexing** | Only changed pieces are calculated again |
| **Pre-filtering, post-filtering** | The rights are checked in the search, or only afterwards |

!! Two halves: filling the index in the background, answering in about a second. They fail and grow separately.
!! Check the rights inside the search. What the model never reads, it cannot tell.
!! Fewer and better pieces make the answer better and the bill smaller.

?? Why is each piece given a fingerprint?
After a change only pieces with a new fingerprint are embedded, and pieces that no longer exist are deleted.
?? Why is it bad to filter by rights after the search?
Most of the best 50 pieces may be forbidden, and then nothing useful is left for the answer.
?? What costs more in this system: the index or the answers?
The answers. Reading the pieces needs many cards, the index only some hundred gigabytes.
?? The answer is wrong, but the right piece was among the five. What do you repair?
The second half: the prompt, the number of pieces, or the model.
?? What do you show if the language model is down?
The pieces that were found, with links to the files.
