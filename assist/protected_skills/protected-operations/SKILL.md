---
name: protected-operations
description: Encrypting or decrypting files with a user passphrase through authorized protected tools. Use when gpg_symmetric_encrypt or gpg_symmetric_decrypt is available.
allowed-tools: gpg_symmetric_encrypt gpg_symmetric_decrypt
---

Use `gpg_symmetric_encrypt` or `gpg_symmetric_decrypt` for passphrase-based `.gpg` files. Inputs may be ordinary workspace files or prior outputs under the thread’s `/tmp` mount. Propose the exact input and an output such as `/tmp/report.gpg` or `/tmp/report.txt` with the relevant tool. All protected outputs use that existing persistent thread scratch area, outside the Git checkout; this is not host-global `/tmp`. The user reviews that action and supplies a masked passphrase through its protected approval. Approval immediately executes that fixed operation after the proposal turn ends. On success the continuation receives only artifact metadata; approval failures are reported to the user. Continue the user’s task from that artifact without repeating the protected operation. Do not move or publish it unless the user requested that location or publication. A changed input requires fresh review.

The authorization is opaque, single-use and short-lived. It is not a file. Never ask for the passphrase in chat, read it with file tools, or put it in shell arguments, environment variables, scripts or documents. Do not replace this workflow with an ordinary `gpg` shell command. If protected tools are unavailable, explain that protected passphrase use is unavailable in this execution.

Ordinary input and output files keep their normal visibility. Decrypting creates plaintext that ordinary tools and people with access to that location can read. Choose the output location with the user; this capability does not make workspace files or their copies secret. Existing edit-files read-first guidance concerns those ordinary files, not the protected passphrase or authorization. Do not read a passphrase as a prerequisite to operating on the user's file.

Only use the specific authorized tool. Additional protected operations require another trusted tool and corresponding instructions; there is no generic secret substitution or secret-reading command.
