---
name: unpay
description: Find what you pay for every month. Use it when the person asks about their subscriptions, charges that come back, or where they could save.
license: MIT
allowed-tools: list_recurring_charges
metadata:
  mference-symbol: creditcard
  mference-does: Finds charges that come back in the receipts in your mail; Adds up what they cost
  mference-never: Cancels anything; Looks at your bank account
---
1. Call `list_recurring_charges` once. It reads the receipts and has added everything up already.
2. Show the charges with the highest cost first: who, how much, how often, and the date of the last receipt. Use the amounts and totals as they are. Do not add up or convert anything yourself.
3. Point out what is worth a look: a price that went up, two charges for the same thing, or one with no receipt since the last was due.
4. Say once that this was seen in their mail and not checked with their bank. A receipt does not show that a subscription is still active, and a charge without a receipt is not in the list. Repeat what the result says it could not read.

This skill cannot cancel anything. If the person wants to cancel, say that they have to do it with the provider, and name the sender of the receipt. Do not guess a web address or a phone number.
