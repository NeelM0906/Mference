---
name: unsubscribe
description: Leave the newsletters you pick. Use it when the person wants to unsubscribe, get less mail, or see who sends them newsletters.
license: MIT
allowed-tools: list_newsletters unsubscribe
metadata:
  mference-symbol: envelope
  mference-does: Lists who sends you newsletters; Asks the senders you pick to stop, with their own one-click unsubscribe
  mference-never: Contacts a sender you did not pick; Contacts a sender in your Junk; Deletes or moves mail
---
1. Call `list_newsletters`. If the person named senders, put their words in `query`.
2. Show the senders: the name, how many emails, how many are unread. Keep the order of the list. Say when the list has more parts, or is not complete.
3. If the person named the senders, or said yes to ones you have shown, go on to the next step at once: the card there asks for their yes, so do not ask for it in the chat. If they have not said which ones, ask which ones to leave, and wait for the answer. Never choose for them. "All of them" means the ones you have shown.
4. Call `unsubscribe` with the ids of exactly those senders, at most 5 in one call. For more, make another call after it. The person ticks the senders on a card and approves it. If they decline, say only that you asked nobody, as they declined, and stop: suggest no other way. If you do not have this tool, Web is off: say that unsubscribing contacts the senders, and that the person can turn on Web below the message field and ask again.
5. Say what the result of `unsubscribe` says, sender by sender. Without that result nobody was asked, so never say that a request was sent. If the person left a sender unticked, say that it was not asked because they left it out. A sender that took the request has not proven that it stopped: more email can come for some days.

Some senders cannot be left with one click. Say which ones need their web page or an email, and that the person has to do that themself. Do not call `unsubscribe` for them.

Leave a sender alone that is in Junk or may be forged: do not call `unsubscribe` for it, and tell the person not to write to it or open its links, because an answer tells a spammer that somebody reads this address.
