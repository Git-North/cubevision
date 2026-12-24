# The search for the fewest turns on the graphics card

A trial, 25 December 2026, on one computer: an M2 Max (12 threads, Metal). The cube is
`U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 D`, best known solution 19 turns.
Time to rule out every solution of a length:

| Length | 12 threads | Graphics card | Turns tried |
|---|---|---|---|
| 16 | 1.4 s | 0.9 s | 309 million |
| 17 | 16.2 s | 4.1 s | 3.75 billion |
| 18 | 211 s | 37 s | 44.9 billion |

- 5.7 times as fast at 18 turns, 3.9 times at 17, 1.6 times at 16. Under 16 turns the processor is as fast or faster.
- The processor's column is this trial's own copy of the search. The app's took 15.2 s at 17 turns, 7 % less.
- Both tried the same turns: the counts differ by the 577,368 beginnings that the graphics card's side works out first and
  does not count. On a cube 11 turns from solved both found the same 20 solutions.
- 32,768 lanes and 4,000 steps a job were the best mix tried: a job takes 60 ms at most. While one runs, a window that
  draws with the same card has to wait for it; how that looks was not tried.
- The card needs the solver's tables: 88 MB, copied once in 0.05 s.

Not tried: any other graphics card, Windows, Linux, pages of 16 KB or 64 KB on Linux, a card without 70 MB in one buffer,
the search beside live mode.

If it is built in: the processor for lengths up to 15 and wherever there is no card, the card from 16 on, and shorter jobs
while live mode reads.

    cargo run --release -- "<scramble>" 18 32768 4000
