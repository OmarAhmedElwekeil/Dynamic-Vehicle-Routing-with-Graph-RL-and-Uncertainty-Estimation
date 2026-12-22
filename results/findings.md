1. **Learning beats the hand-made rule by a lot.** Every PPO model serves far more orders than Nearest
   Neighbor (about 57% → 87–93% on a normal day). Nearest Neighbor drives the least because it chases the
   closest order and lets distant or later deadlines expire.
2. **The graph matters.** With the same number of parameters (~140k), PPO + GAT serves about 5 points more
   orders than PPO + MLP on every test (92.5% vs 87.4% on normal days), with almost the same distance. Looking
   at all customers and roads together helps more than looking at each customer on its own.
3. **PPO + GAT beats OR-Tools re-planning on orders served** in all three tests (+1.3 orders per day on
   normal days; better on 74% of days, worse on 16%). It does so by **driving more** (≈ 579 vs 493 distance):
   OR-Tools is more fuel-efficient but loses more orders. The reward values a lost order at 1,000 distance
   units, so for this reward the trade is worth it. OR-Tools was limited to 0.5 s per re-plan and plans
   with the expected travel time at the moment of re-planning.
4. **The uncertainty features did not improve service.** PPO + GAT + uncertainty served slightly *fewer*
   orders than PPO + GAT (−0.08 orders per day on normal days, 95% CI −0.14 to −0.03; similar in the harder
   tests) but drove slightly *less* (−8.5 distance per day, CI −11.3 to −5.9). The difference is small and
   is a trade-off, not a win. A likely reason: the masks and the reward already penalise late arrivals, and
   the deterministic part of traffic (rush hours) is already in the expected travel time, so the extra
   per-road spread adds little the GAT cannot already infer from location and time.
5. **Harder tests.** With 30 customers (never seen in training) all methods lose more orders, but the
   ranking stays the same (GAT 81.3% > MLP 77.0% > OR-Tools 73.7% > NN 43.1%). With 50% heavier traffic than
   expected, every method drops 4–5 points; GAT still leads (88.2%).
6. **Layouts.** Clustered days are easiest for everyone (GAT 97.8%), random days hardest (GAT 87.4%).
7. **Uncertainty accuracy.** On normal test days the ensemble's 90% interval contains the real travel time
   93.5% of the time (slightly too cautious). Under worse traffic it drops to 81.6% (over-confident), as
   expected for traffic it never saw.
8. **Speed.** A PPO decision takes about 6–8 ms for one day on its own and ~0.03 ms when thousands of days
   are run together on the GPU; OR-Tools needs about 200 ms per decision on the CPU.
9. **Seeds.** Results are stable across the 3 training seeds (standard deviation ≤ 0.6 points of orders
   served). All 9 runs finished the planned 450 PPO updates (~15M decisions each).
