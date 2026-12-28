---
name: leak-check
description: Compare your services with known breaches. Use it when the person asks whether their data was leaked, or which passwords to change.
license: MIT
allowed-tools: check_leaks
metadata:
  mference-symbol: lock
  mference-does: Downloads a public list of data breaches; Compares it on this Mac with the services that write to you
  mference-never: Sends your address or anything else about you; Asks for a password
---
1. Call `check_leaks` once. If you do not have this tool, Web is off: say that the check downloads a public list, and that the person can turn on Web below the message field and ask again. Do not ask for their data.
2. For each service in the result, say when the breach was and what kind of data it held. Start with those that held passwords. Give the source of the list.
3. Say what the comparison can show: the service had a breach. It does not show whether this person's account was in it.
4. Give the next steps for those services: change the password there, and everywhere else the same one is used. Turn on two-step sign-in where the service has it. Go to the service's own site, not through a link in an email.
5. If nothing matched, say that none of the services seen in their mail is on the list. Do not say that they are safe. Not every breach is known, and a service that never wrote to them was not compared.

Never ask for a password, and tell the person not to write one in the chat.
