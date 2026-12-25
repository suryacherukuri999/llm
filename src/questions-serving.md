title: 20 questions: serving many people
sum: Batching, paging, prefix cache, many cards, routing, scaling, trouble at night, cost, RAG and safety: the last twenty questions, with short strong answers.
words: interview questions answers llm serving many users quiz practice mock interview prepare troubleshooting
---
One user on one card is the first half of the job. The second half is a thousand users at the same time, a machine that breaks at night, and a bill at the end of the month. Here are the questions about that. Out loud first, then open.

> ex: From the kitchen to the restaurant|A good cook can make one perfect plate. A restaurant needs more: who sits where, what is cooked together, what happens when a cook is ill, and does the evening earn money? The interviewer wants to hear if you can run the restaurant.

## Where each question lives
::flow The road of a request, with the numbers of the questions
User:c@0,0 | Router, 10:lb@1,0 | Queue, 3 and 13:q@2,0
Screens, 11 to 15:ok@0,1 | More copies, 12:x@1,1 | Batch, 1 and 5:hl@2,1
Cache in blocks, 2 and 4:cache@1,2 | Many cards, 6 to 9:s@2,2
User > Router, 10
Router, 10 > Queue, 3 and 13
Queue, 3 and 13 > Batch, 1 and 5
Batch, 1 and 5 > Many cards, 6 to 9
Many cards, 6 to 9 <> Cache in blocks, 2 and 4
Queue, 3 and 13 ~> More copies, 12
More copies, 12 ~> Screens, 11 to 15
::

## Batches and the cache
::batch Continuous batching: a free place is used in the next step
x: steps
row Place 1: Ap, A, A, A, A, A*, Fp, F, F*
row Place 2: Bp, B*, Dp, D, D, D, D, D, D*
row Place 3: Cp, C, C, C*, Ep, E, E*, Gp, G*
say: p=reads the prompt, d=writes, i=empty
order: A, B, C, D, E, F, G
::

::ask Questions 1 to 5
1. What is the difference between static and continuous batching? || Static batching starts the next group when the longest answer of the old one is finished, so the places of the short ones stay empty. Continuous batching decides again after every step: who is finished leaves, who waits comes in. In our small simulation static batching left 75% of the places empty. More: [batching](batching.html)
2. Which problem does PagedAttention solve? || Nobody knows how long an answer will be. Old servers reserved the longest possible piece for each request and wasted 60 to 80% of the cache memory. PagedAttention cuts the memory into blocks of 16 tokens, and a table says where they lie, like the pages of an operating system. More: [pages](paged-attention.html)
3. The KV cache is full. What happens? || New requests wait. If running ones need more room, the scheduler throws out the newest one, frees its blocks and calculates them again later. This is called preemption. The user sees a pause in the text. If it happens often, allow fewer requests at once or add memory. More: [the scheduler](scheduling.html)
4. How does prefix caching work, and how do you write prompts for it? || Each full block gets a name made from its tokens and the name of the block before. A new request reuses all blocks up to the first difference. That saves reading, not writing. So fixed things stand first and changing things last. One date at the top destroys every hit. More: [prefix caching](prefix-caching.html)
5. What is chunked prefill good for? || A long prompt would stop the text of all others while it is read. So it is cut into pieces. Each step has a budget: first one token for every writer, then a piece of the prompt. A small budget gives a smooth text, a large one a quicker first word. More: [chunks](chunked-prefill.html)
::

## Many cards
::bars Llama 3.1 70B in BF16, one user: tokens per second (calculated)
2 cards | 43 | 43 | hot
4 cards | 77 | 77 | warm
8 cards | 130 | 130 | good
::

Four times as many cards, but only three times the speed: the exchange between the cards takes a fixed time in every step.

::ask Questions 6 to 10
6. When do you give prefill and decode separate cards? || In a large service with long prompts. Reading and writing no longer disturb each other, and each side can grow alone. The price is that the KV cache must travel: about 1 GB for 8,000 tokens with the 8B model, 0.02 seconds in a fast network. Small services take chunked prefill. More: [disaggregation](disaggregation.html)
7. Tensor or pipeline parallel? || Tensor parallelism cuts every matrix, so all cards work on the same token and it gets faster. It needs two exchanges per block, so it stays inside one server with NVLink. Pipeline parallelism gives each card some blocks. It needs little network, but one answer does not get faster. Copies stand on top of both. More: [many cards](parallel-serving.html)
8. What is special about a mixture of experts? || It saves calculating, not memory: all experts must be loaded. They lie on many cards, and in every block the tokens travel to their experts and back, so the network counts. The busiest card decides the speed, so popular experts get copies. And it needs big batches. More: [serving experts](moe-serving.html)
9. A thousand customers, each with their own LoRA. How? || The base model is loaded once, and each request names its adapter. The big multiplication runs for all together, the small one for each adapter. Popular adapters stay on the card, the others wait in the normal memory. Merge only for a customer who fills a card alone. More: [many LoRAs](many-loras.html)
10. Ten copies of a model. Which one gets the next request? || Not simply the emptiest one. A copy that knows the beginning of this chat saves nearly all the reading. Good routers add two numbers: tokens that must still be read there, and work that already waits there. In our simulation "always the emptiest" had to read six times as much. More: [routing](autoscaling-routing.html)
::

## Running it every day
::steps Question 13: "The first word is suddenly three times slower." Check in this order
Queue | more requests than usual, or did a copy die? | most common
Prompt length | a new customer with very long texts? | look at p95, not the average
Prefix hits | did somebody change the first line of the prompt? | look at the last release
Preemptions | is the cache full? | fewer at once
The machine | is one card hot and slow? | compare the copies
::

::ask Questions 11 to 16
11. Which numbers do you watch? || For the users: p95 of TTFT and TPOT, and errors. For the capacity: length of the queue, KV cache in use, running requests, prefix hits, preemptions. Not the "GPU utilisation": it shows 100% even with one single user. More: [monitoring](monitoring.html)
12. When do you add copies, and why is it hard? || When the queue grows, the KV cache is nearly full, or TTFT gets worse. It is hard because a new copy needs minutes: find a card, load the weights, warm up. So keep a reserve, start early, and let old copies finish their answers before you stop them. More: [scaling](autoscaling-routing.html)
13. The first word is suddenly three times slower. What do you check? || The queue, then the prompt lengths, then the prefix hits, then preemptions, then single machines. TTFT is queue plus prefill, so I first split it into these two parts. The picture above shows the order. More: [monitoring](monitoring.html)
14. How do you test how much a server can carry? || With texts like the real ones, sent at random moments, without waiting for the answers. I raise the rate step by step and draw p95 of TTFT and TPOT. The capacity is the highest rate at which both limits still hold. This is called goodput. More: [benchmarks](benchmarking.html)
15. What does a million tokens cost on your own card? || Price per hour divided by tokens per hour. An H100 for 3 dollars that writes 8,600 tokens per second: 0.10 dollars per million. If it is busy only 30% of the time, 0.32. So empty time is the most expensive part. More: [cost](cost-per-token.html)
16. Which engine do you take? || vLLM first: many models, all standard techniques, the usual API. With many equal beginnings or a large mixture of experts I also test SGLang, for one fixed model on NVIDIA cards TensorRT-LLM, on a laptop llama.cpp. All speak the same API, so I can change later. More: [engines](serving-engines.html)
::

::bars Question 15: the same card, 3 dollars per hour, 8,600 tokens per second when full
Full all day | 0.10 dollars | 0.096 | good
Busy 60% of the time | 0.16 dollars | 0.161 | warm
Busy 30% of the time | 0.32 dollars | 0.321 | hot
::

## Around the model
::ask Questions 17 to 20
17. Temperature is 0, and still two answers are different. Why? || The dice are gone, but not the rounding. The sum of floating point numbers depends on the order, and the order depends on the batch, so on the other users. If two tokens are nearly equal, a tiny difference changes the choice, and from there the text goes another way. More: [same question](same-question.html)
18. RAG or fine-tuning? || RAG for facts: they can change every day, they have sources, and rights can be checked. Fine-tuning for behaviour: a tone, a format, a narrow skill. First try a [good prompt](prompting.html) with examples, then RAG, and train only if tests show that it is needed. More: [RAG](rag.html)
19. What is prompt injection, and what do you do about it? || For a model, rules and data are the same kind of text, so a web page can contain orders. No filter catches all of them. So limit what a fooled model can do: rights are checked in code, dangerous actions need a person, and foreign text never comes together with secret data and a way out. More: [guardrails](guardrails.html)
20. How many cards do you need for 100 questions per second? || Take the machine time of one question. 8B on an H100, 2,000 tokens in and 300 out: 0.06 s for reading and 0.035 s for writing, about 0.1 s. So at most 10 per second, with a reserve 7. That makes 15 cards. With stored beginnings fewer. More: [the big estimate](estimate-70b.html)
::

These were all sixty. For the evening before the interview there is [one page with everything](last-day.html).

!! Say what the user feels (first word, smooth text), then what the machine does, then what it costs.
!! With trouble: split the time into queue, reading and writing before you guess.
!! For "how many cards" use machine time per question, and plan with 70% load.

?? What is goodput?
The number of requests per second that are answered within the time limits.
?? Your prompt begins with the current time. What does that cost?
No stored block fits any more, so every request is read completely.
?? Which one needs the fast network: tensor parallelism or copies?
Tensor parallelism, with two exchanges in every block. Copies do not talk to each other.
?? A card costs 3 dollars per hour and writes 5,000 tokens per second. What does a million cost?
5,000 × 3,600 = 18 million per hour, so 3 ÷ 18 = 0.17 dollars.
?? How do you switch off a copy without cutting anybody off?
No new requests, let the running answers finish, then stop. This is called draining.
