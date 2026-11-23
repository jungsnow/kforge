# 01 one launch at 1 and 2 tokens (slower)

Same source as 00 with `variant.txt` = 7: at 1 and 2 tokens the kernel-1 work items and the kernel-2 band blocks
are blocks of one kernel (`kb_i512_t1/t2`). A band block puts its weights in flight, polls one done flag per work
item (the flag value is the dispatch id), then reads h.

Result (`kforge dev explore` against 00): 20.96 us at 1 token and 35.69 at 2, against 14.14 and 21.84.
At 1 token it uses 732 W against 888 W for 00: the chip waits more.

Why (thread trace at 1 token, per wave of a band block, 13.3 us of life):
- Its loads stall at issue behind the streams of the two work-item blocks on the same compute unit: 0.4 to 0.95 us
  for each dependent load, 5.5 us until its weight stream is issued.
- Loads return in issue order, so the flag polls and the h loads wait for the block's own weights (6.2 us).
- Total wave time is 22.0 M against 11.7 M quad-cycles for 00 (counters).

A one-launch form that could win must not put separate band blocks next to streaming work items: every block would
do its kernel-1 share first, start its kernel-2 weights when its own stream ends, and take h from an uncached,
tagged buffer.
