---
title: HR Assistant
emoji: 🧑‍💼
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Multi-agent HR assistant (policy Q&A, leave, tickets)
---

# HR Assistant (demo)

A multi-agent HR assistant over the fictional Veltrix HR corpus. Pick an employee in the sidebar and
ask about leave policy, your leave balance, or raise an HR ticket.

This is a demo deployment: identity comes from the employee picker (`AUTH_MODE=header`), so anyone can
act as any sample employee. All people and data are fictional. Changes (leave requests, tickets, chats)
reset whenever the Space restarts.

API: `POST /chat` with header `X-Employee-Id: E2004` and body
`{"session_id": "demo-1", "message": "How many sick days do I get?"}`. Health: `GET /health`.
