# 02 kernel 2 with its whole weight stream issued at once, 1 and 2 tokens (slower)

00 plus `k2e_i512_n1/n2` (`variant.txt` = 11): kernel 2 finds its experts from the routing table itself, issues the
h loads, then puts all its weights in flight (18 loads a wave at 1 token, 36 at 2) and computes when they are back.

Result (`kforge dev explore` against 00): 14.87 us at 1 token (0.952x) and 25.18 at 2 (0.865x). Kernel 2 alone:
6.4 us against 5.7, and 11.5 against 8.3.

Lesson: the same as for the pure read. More than about 8 loads in flight per wave is slower, so an early start
must keep the rolling window.
