---
name: weekly-review
description: Looks over the past week and drafts a short summary. Use it when the person asks for a weekly review, a recap of the week, or what is still open.
license: MIT
allowed-tools: find_events search_files create_note
metadata:
  mference-does: Reads this week's events; Searches your files for notes from this week; Offers to save one summary note
  mference-never: Changes your calendar; Sends anything
---
# Weekly review

1. Find the events from Monday of this week up to today with `find_events`.
2. Search the person's files with `search_files` for notes about those events. Search at most three times.
3. Write three short lists: what was finished, what moved to another day, and what is still waiting. Name the event or
   file each point comes from. If a list is empty, say so in one line.
4. Offer to save the lists as a note called "Week in review". Call `create_note` only when the person says yes.

If the calendar cannot be read, say so and go on with the files.
