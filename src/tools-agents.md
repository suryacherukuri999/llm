title: Tools and agents: a model that can do things
sum: A model can only write text. How it still looks up the weather, runs code and books a table, how a loop turns it into an agent, what goes wrong, and what agents mean for the server.
words: function calling tool use tool calling agent loop react mcp model context protocol parallel tool calls agentic workflow multi-agent human in the loop sandbox least privilege step limit trajectory evaluation ai agents orchestration
---
A model reads tokens and writes tokens. It cannot open a website or send a mail. But it can **write down what should be done**, and a normal program can do it. That is the whole secret of tools. The model decides, your program acts.

> ex: The cook and the helper|A cook must not leave the kitchen. So the cook writes a note, "two lemons, please", and a helper runs to the market. The helper comes back with the lemons, or with "sold out". Then the cook thinks again. The cook never touches the market, and the helper can refuse a note that says "steal them".

::seq One tool call from start to end
You | App | Model | Weather service
0>1: Umbrella in Hamburg?
1>2: question + list of tools
2=>1: weather(city = "Hamburg")
1: checks the call, then runs it
1>3: normal web request
3>1: rain, 12 degrees
1>2: everything so far + result
2+>0: Yes, take one. It rains.
::

Note that the model was called **twice**. The first time it wrote the red line, a request. The second time it wrote the answer.

## How does the model know its tools?
They are described in the request, as plain text with a fixed form (JSON). The description is all the model ever sees, so write it as for a new colleague:

::note The description of one tool
"name": "weather" || short and clear
"description": "Weather for one city today. Not for forecasts." || when to use it, and when not
"parameters": { "city": "text, for example Hamburg" } || what it needs
"required": ["city"] || what must not be missing
::

In training the model saw many such lists with good calls. And the server can force the right form with [structured output](structured-output.html), so that every call can be read by a program. Correct form does not mean correct content: the city can still be wrong.

## The loop: that is an agent
An **agent** is a model with tools in a loop. It thinks, calls a tool, looks at the result and decides again, until the job is done. (The name **ReAct**, from reasoning and acting, comes from a paper of 2022.)

::flow The loop of an agent
Goal:c@0,0 | Think:hl@1,0 | Done?:p@2,0
Look at the result:s@0,1 | Tool runs:w@1,1 | Answer:ok@2,1
Goal > Think
Think > Done?
Done? +> Answer: yes
Done? > Tool runs: no
Tool runs > Look at the result
Look at the result > Think
::

```python
import json

def weather(city):
    return {"Hamburg": "rain, 12 degrees"}[city]
tools = {"weather": weather}

script = iter([                          # stands for the real model
    '{"tool": "weather", "args": {"city": "Hamborg"}}',
    '{"tool": "weather", "args": {"city": "Hamburg"}}',
    '{"answer": "Yes, take an umbrella. It rains, 12 degrees."}'])
def model(messages):
    return next(script)

def agent(question, max_steps=5):
    messages = [("user", question)]
    for _ in range(max_steps):                           # never without a limit
        reply = json.loads(model(messages))
        messages.append(("model", reply))
        if "answer" in reply:
            break
        try:                                             # the program acts, not the model
            result = tools[reply["tool"]](**reply["args"])
        except Exception as e:                           # an error is also a result
            result = f"error: {type(e).__name__} {e}"
        messages.append(("tool", result))
    return messages

for who, what in agent("Do I need an umbrella in Hamburg?"):
    print(who, what)
# user Do I need an umbrella in Hamburg?
# model {'tool': 'weather', 'args': {'city': 'Hamborg'}}
# tool error: KeyError 'Hamborg'
# model {'tool': 'weather', 'args': {'city': 'Hamburg'}}
# tool rain, 12 degrees
# model {'answer': 'Yes, take an umbrella. It rains, 12 degrees.'}
```

The spelling mistake is on purpose. The program does not crash. It gives the error back as text, and the model repairs its call.

### Several tools at once
If two calls do not need each other, a good model asks for both in one reply, and the program runs them at the same time:

::lanes Weather, calendar and train times
x: 0, 1 s, 2 s, 3 s, 4 s
lane One by one :: 0-1 weather:cool; 1-2 calendar:warm; 2-3 trains:new; 3-4 answer:ok
lane Together, 1 :: 0-1 weather:cool; 1-2 answer:ok
lane Together, 2 :: 0-1 calendar:warm
lane Together, 3 :: 0-1 trains:new
::

## A fixed way is often better
::stack Who decides the next step?
cols: | Workflow | Agent
{plain} Next step | your code | the model
{plain} Good for | known steps: read, sort, answer | open tasks: "find out why the test fails"
{plain} Time and price | known before | can be anything
{plain} Test | easy, step by step | hard, every run is different
::

Start with a workflow. Take an agent only when you cannot write down the steps beforehand. There is a hard reason for this, mistakes multiply:

::curve How often a long job succeeds, if one failed step ruins it
x: number of steps
y: jobs that succeed, in %
xr: 0, 30
yr: 0, 104
xt: 0=0, 10=10, 20=20, 30=30
yt: 0=0, 50=50, 100=100
line 99% per step [good]: 0 100, 5 95, 10 90, 15 86, 20 82, 25 78, 30 74
line 95% per step [warm]: 0 100, 5 77, 10 60, 15 46, 20 36, 25 28, 30 21
line 90% per step [hot]: 0 100, 5 59, 10 35, 15 21, 20 12, 25 7, 30 4
::

A step that is right in 95% of cases sounds good. Ten of them in a row succeed only in 60%. So agents need ways to notice and repair mistakes: tests, checks, a look at the result.

## What goes wrong, and what helps
::stack Typical failures of agents
cols: Failure | Help
{hot} Goes in circles | limits for steps, time and money. Stop if the same call comes twice
{hot} Wrong tool or wrong values | fewer tools, better descriptions, check every value
{warm} A tool is down | give back a short error text, allow one more try
{warm} Does the same thing twice (two orders!) | give each order a number, so a repeat changes nothing
{warm} Forgets the goal in a long job | [shorten the context](context-window.html), keep the goal as a fixed line
::

The model may be fooled by a text that it reads. So the program sets the borders, never the prompt:

::stack Rights by danger
cols: Action | Example | Rule
{good} Only reads | search, weather | allowed
{warm} Can be undone | write a draft, change a file in a test folder | allowed, but written into a log
{hot} Cannot be undone | pay, send, delete | a person must click yes
{plain} Runs unknown code | a script by the model | only in a closed box (**sandbox**) without network and secrets
::

## One plug for all tools: MCP
Every app and every tool used to need its own connection. **MCP** (Model Context Protocol, since November 2024) is an open standard for this, like USB for devices. A tool is offered once by an MCP server, and every app that speaks MCP can use it.

::flow Three apps and four tools: 7 connections instead of 12
Chat app:c@0,0 | Code editor:c@0,1 | Phone app:c@0,2
MCP:hl@1,1
Files:st@2,0 | Calendar:s@2,1 | Database:db@2,2 | Web search:s@2,3
Chat app > MCP
Code editor > MCP
Phone app > MCP
MCP > Files
MCP > Calendar
MCP > Database
MCP > Web search
::

> warn: A foreign tool is foreign code and foreign text|Its description goes into your request and its results too. Use only servers you trust, and give them only the rights they need.

## What agents mean for the server
Each step sends **everything so far** again. Take a start of 2,000 tokens (rules and tools) and 1,500 new tokens per step:

::bars Tokens to read for a job with 30 steps
Without a prefix cache | 712,500 | 712500 | hot
With a prefix cache | 45,500 | 45500 | good
::

So an agent is the strongest reason for [prefix caching](prefix-caching.html): almost the whole request is old. Three more things are special. The text must have a fixed form, so [grammar masks](structured-output.html) run all the time. Between two steps there is a pause while the tool works, and the cache of this user should survive it ([other memory](kv-offloading.html) helps). And one click by a person can start 50 requests, so limits must count tokens and jobs, not clicks.

> tip: Say it like this in an interview|"Tool calling means the model outputs a structured request, and my code validates and executes it, then feeds the result back. An agent is that loop with a stop condition. Errors compound: 95% per step is only 60% after ten steps, so I prefer fixed workflows where the steps are known. I enforce permissions in code, sandbox execution, and ask for approval for irreversible actions. On the serving side, agents are long shared prefixes with small additions, so prefix caching dominates the cost."

## The official words
| They say | It means |
| **Function calling** | Another name for tool calling |
| **Parallel tool calls** | Several tools are started at the same moment |
| **Human in the loop** | A person must say yes before something important happens |
| **Least privilege** | Only the rights that are really needed |
| **Trajectory** | All steps of one job, from the question to the end |
| **Multi-agent system** | Several agents share a job |
| **Orchestration** | Deciding who does what, and when |

!! The model writes what should be done. A normal program checks it and does it.
!! An agent is a model with tools in a loop, with a limit.
!! Rights are set in the program, never in the prompt.

?? What exactly does the model do when it "calls" a tool?
It writes a text in a fixed form with the name of the tool and its values. The program around it runs the tool.
?? Why must errors of a tool go back to the model?
So that it can repair the call or try another way. In the example it corrected the wrong city name.
?? A step succeeds in 95% of cases. What happens over 10 steps?
0.95 to the power of 10 is 0.6. Four of ten jobs fail, if nothing notices and repairs the mistakes.
?? When is a workflow better than an agent?
When the steps are known before. It is cheaper, quicker and easier to test.
?? Why does an agent profit so much from a prefix cache?
Every step sends the whole history again. Only the last 1,500 tokens are new, all the rest is found in the cache.
