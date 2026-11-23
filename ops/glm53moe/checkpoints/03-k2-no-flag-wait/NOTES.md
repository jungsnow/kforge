# 03 kernel 2 reads no owner flag at 1 token (+1.4 % at 1 token)

00 with one change in `k2_body`: with one token every pair is the first use of its expert, so `k2_i512_n1` does not
load the owner flags that kernel 1 wrote.

Result (`kforge dev explore` against 00): 14.07 us against 14.27 at 1 token (1.014x, all 3 runs agree); other token
counts within noise.

What the trace showed: the 1.1 us wait at the start of kernel 2 did not go away, it moved to the next load. The
first data-carrying load of a kernel returns about 1.0 us after it is issued, whatever it reads (here the routing
table, which no kernel wrote). The h rows that kernel 1 wrote arrive 0.09 us after that. So the wait is a start-up
round trip, not a penalty for data written by the previous kernel. Only one dependent step (0.2 us) was saved.
