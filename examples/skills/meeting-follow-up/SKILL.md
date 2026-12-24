---
name: meeting-follow-up
description: Turns notes from a meeting into tasks and a draft follow-up mail. Use it when the person pastes or names meeting notes and asks what to do next.
license: MIT
allowed-tools: search_files find_events add_reminder draft_mail
metadata:
  mference-does: Finds the meeting's notes in your files; Adds the to-dos you agree to; Prepares a follow-up mail
  mference-never: Sends the mail; Changes or deletes an event
---
# Meeting follow-up

1. Use the notes in the chat. If there are none, find them with `search_files`. Use `find_events` only to check the day
   of the meeting.
2. List the decisions, then the tasks. For each task give who does it and by when, exactly as the notes say. Write
   "no date given" when there is none. Never guess an owner or a date.
3. Ask which tasks are the person's own. Add only those with `add_reminder`.
4. Offer a short follow-up mail to the people who were there. Prepare it with `draft_mail` when the person says yes.
   The person sends it.
