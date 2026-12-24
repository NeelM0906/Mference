---
name: trip-packing
description: Makes a packing list for a trip from its dates, place and plans. Use it when the person is packing or asks what to bring.
license: MIT
allowed-tools: find_events web_search
metadata:
  mference-does: Reads the trip's days in your calendar; Looks up the weather there; Writes a packing list
  mference-never: Books or buys anything; Changes your calendar
---
# Trip packing

1. If the person did not say where and when, look for the trip with `find_events`. If it is still not clear, ask one
   question.
2. Look up the usual weather for that place and month with `web_search`. Search once. Say where the weather comes from.
3. Read [the list of basics](references/basics.md) and leave out what does not fit the trip.
4. Write the list in groups: papers, clothes, washbag, devices, and things for the plans in the calendar. Give a number
   for clothes: one set a day up to seven days, then assume they can be washed.

Keep it to one screen. End with the two things people forget most for this kind of trip.
