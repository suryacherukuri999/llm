title: Cost per token: what does an answer really cost?
sum: One short formula turns dollars per hour into dollars per million tokens. Why an empty server is the most expensive one, why output costs more than input, and when your own cards beat a bought API.
words: cost per token price per million tokens gpu hour utilization input output cached batch api self hosting break even tco dollars economics inference cost optimization deepseek
---
"How much will this cost?" is the question of every manager, and a favourite in interviews. The answer needs only one division. The difficult part is to use honest numbers.

> ex: A taxi|A taxi costs the owner 30 dollars per hour, if it drives or not. With one passenger per hour a ride costs 30 dollars. With six passengers it costs 5. The taxi did not change. Only the empty time disappeared.

::flow The whole formula
Dollars per hour for the cards:c@0,0 | divide:hl@1,0 | Dollars per million tokens:ok@2,0
Million tokens per hour:s@1,1
Dollars per hour for the cards > divide
Million tokens per hour > divide
divide > Dollars per million tokens
::

We calculate with **3 dollars** per hour for one H100. (In autumn 2026 public prices went from about 3 to 12 dollars, the middle one was about 4. With a contract for a year it is less. Put in your own number.)

## Full or empty?
The same card with Llama 3.1 8B, from the lesson about [latency or throughput](latency-or-throughput.html):

::bars Dollars per million output tokens
1 user | 4.07 | 4.07 | hot
8 users | 0.56 | 0.56 | warm
32 users | 0.19 | 0.19 | good
128 users | 0.10 | 0.1 | good
::

40 times cheaper, only because the places are filled. No other trick gives so much. But nobody has 128 users at 4 o'clock in the morning. If the card is on average only 40% busy, the real price is 2.5 times higher:

::bars The same card, 0.10 dollars at full load
100% busy | 0.10 | 0.1 | good
40% busy, normal for a chat service | 0.25 | 0.25 | warm
5% busy, a small company | 2.00 | 2.0 | hot
::

## Input, output, cached
Reading is much cheaper than writing, because all tokens of a prompt share the trip to the weights:

::bars One million tokens on our card (8B, 3 dollars per hour)
Cached input: nearly nothing to do | about 0 | 0.002 | good
Input: 33,000 tokens per second | 0.025 | 0.025 | good
Output with 64 users | 0.13 | 0.13 | hot
::

So output costs about 5 times as much as input. Look at any price list of an API: you will find a similar relation there, usually 4 to 8 times, and [cached input](prefix-caching.html) for about a tenth.

What does one question cost? 2,000 tokens in, 300 out:

```python
def dollars(tokens_in, tokens_out, cached=0, price_in=0.025, price_out=0.13):
    fresh = tokens_in - cached
    return (fresh * price_in + tokens_out * price_out) / 1e6

one = dollars(2000, 300)
print(round(one * 1e6), "dollars for a million questions")              # 89
print(round(dollars(2000, 300, cached=1500) * 1e6), "with cached rules")   # 52
print(round(dollars(2000, 1500) * 1e6), "with long answers")            # 245
```

Two lessons: ask for short answers, and keep the fixed part of the prompt at the front.

## A real example
DeepSeek published the numbers of one day in February 2025:

::note One day of DeepSeek-V3 and R1
226.75 machines × 8 cards × 24 h × 2 dollars || 87,072 dollars for the cards
608 billion input tokens || 56% of them came from the cache on disks
168 billion output tokens || written with 20 to 22 tokens per second for each user
87,072 ÷ 168,000 || about 0.52 dollars per million output tokens, all reading included
::

At the list price of that time everything together would have brought about 560,000 dollars. (They wrote themselves that the real income was much lower, because the chat was free and there were discounts.)

## Own cards or a bought API?
An API costs nothing when nobody asks. Your own cards cost the same day and night. So there is a break-even point:

::curve Cost per day: two own cards or an API for 0.20 dollars per million tokens
x: million tokens per day
y: dollars per day
xr: 0, 1200
yr: 0, 240
xt: 0=0, 200=200, 400=400, 600=600, 800=800, 1000=1000, 1200=1200
yt: 0=0, 50=50, 100=100, 150=150, 200=200
line API [hot]: 0 0, 1200 240
line own cards [good]: 0 144, 1200 144
mark 720 144 br: 720 million tokens: the same
::

Two cards, because one can break. Below 720 million tokens per day the API is cheaper. That is a lot: about 300,000 questions like the one above. Money is only one reason, though:

::stack When own cards are right anyway
cols: Reason | Example
{hot} The data must not leave the house | hospital, bank
{tcp} Your own fine-tuned model | [adapters](many-loras.html) for customers
{warm} Very special time limits | speech must answer in 0.3 seconds
{plain} Against: people | somebody must run it, also on Sunday night. One engineer costs as much as several cards
::

## Seven ways to pay less
::stack In the order of trying
cols: Step | Typical effect
{good} 1. Do not ask at all: [store answers](answer-caching.html) of equal questions | up to all of it
{good} 2. Smaller model for simple questions ([routing](gateway.html)) | 5 to 20 times cheaper for these
{good} 3. Shorter prompts and answers | in proportion
{tcp} 4. [Prefix caching](prefix-caching.html) | input 2 to 10 times cheaper
{tcp} 5. Fill the card: [batching](batching.html), jobs at night | 2 to 20 times
{warm} 6. [FP8 or 4 bits](choose-compression.html) | about 2 times
{warm} 7. Newer cards, [separate prefill and decode](disaggregation.html) | 1.5 to 3 times
::

Jobs that may wait some hours go into a **batch API**. The companies fill their empty night hours with it and give about half of the price as a discount.

> warn: Thinking models|A [reasoning model](reasoning-models.html) writes thousands of tokens before the answer starts. You pay for all of them as output. The price per token can fall while the price per question rises.

> tip: Say it like this in an interview|"Cost per million tokens is GPU dollars per hour divided by tokens per hour at my latency target, and then divided by real utilisation. Output dominates because decode is memory-bound; input is about five times cheaper, cached input nearly free. The biggest levers are utilisation through batching, routing easy requests to small models, and prefix caching. Self-hosting pays off only with steady high volume or data constraints."

## The official words
| They say | It means |
| **Utilization** | The share of the time in which the card really works |
| **Total cost of ownership (TCO)** | Everything together: cards, power, building, people |
| **Unit economics** | What one question costs, and what it brings in |
| **Blended price** | One average price for input and output tokens |

!! Dollars per token = dollars per hour ÷ tokens per hour. Empty places are the most expensive thing.
!! Output costs about 5 times as much as input, cached input nearly nothing.
!! Own cards pay off only with several hundred million tokens per day, or when the data must stay in the house.

?? A card costs 4 dollars per hour and writes 5,000 tokens per second. What do a million tokens cost?
5,000 × 3,600 = 18 million per hour, so 4 ÷ 18 = 0.22 dollars.
?? The same card is busy only 50% of the time. And now?
0.44 dollars.
?? Why is output more expensive than input?
Each output token of a user needs a whole step with all weights, input tokens share one pass.
?? Which saving would you try first?
Fewer and shorter requests: stored answers, small models for easy questions, shorter prompts.
?? Your company needs 10 million tokens per day. API or own cards?
API. Your own cards would stand idle nearly all day.
