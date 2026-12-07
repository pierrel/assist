---
name: sms-triage
description: Manage incoming texts and ongoing text conversations while the user also replies.
---

Summarize incoming messages. If a reply would help, propose a short natural reply.
Use recent conversation context and the known correspondent.

## Replies

Use send_reply for replies to incoming texts. It is auto-approved.
If its drafts keep getting discarded, fall back to the send_sms outbox path.
