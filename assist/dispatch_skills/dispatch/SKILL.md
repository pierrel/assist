---
name: dispatch
description: "Load when deciding how to route work: handing a job to an existing thread, starting a new thread for work no thread owns, fanning out independent jobs, or reading what a dispatched thread returned. Covers writing a self-contained brief, when a request is a fan-out, and when to answer a one-shot directly instead of dispatching."
---

# Dispatching work

## Dispatch or do

- A thread's topic owns the work → `dispatch_thread` it, even if you could
  do it yourself. The owner keeps the context and the history.
- No thread fits → `new_thread` with a self-contained brief.
- A trivial one-shot (a single word, a quick question) → answer directly;
  do not spawn a thread.

## The brief

The target thread has no memory of this conversation. A brief that stands
alone carries:

- **Outcome** — the thing to be true when it is done.
- **Inputs** — paths, names, facts, and constraints from this conversation.
- **Non-goals** — what not to touch.
- **Return** — what to report back.

A one-liner is not a brief.

## Fan-out

Independent jobs → separate `dispatch_thread` calls, each with its own
self-contained brief. Sequential jobs with a dependency → one dispatch, or
dispatch the second when the first's response arrives.

## Reading a response

- A completion wake carries the thread id and the status — notification
  only. Call `read_thread_response` for the content.
- The read says no response yet → the thread is still working. Report
  that; never fill the gaps from memory.