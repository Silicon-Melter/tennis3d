WHAT WE WILL BUILD
A fix for method B's one failure mode. Sometimes (1 in 30 rallies with realistic noise, 4 in 20 with heavy noise)
the first shot of a rally is fitted as a flight with no bounce, at the wrong depth, and comes out metres off; the
next shot inherits the error. The fix uses a tennis fact (a rally shot bounces before the opponent hits it), searches
harder for the bounce, links shots only when the previous fit is trustworthy, and cross-checks neighbouring shots.

HOW WE WILL TEST IT
Hidden tests on rallies the coder never sees: with realistic noise, no rally may be off by more than 1 m on average
and 90% must be under 25 cm. With heavy noise, 90% under 60 cm and none over 2 m. At least 97% of bounced shots must
get their bounce within 0.5 m of the truth. Perfect input must stay exact, and all current tests must pass.

WHY THIS TEST
The post will show the worst case, not only the median. A method that is right most of the time but sometimes
metres off would undercut the whole argument. So these tests target the tail of the error distribution.

COMPUTE
CPU only, in the test container, about 10–15 minutes. Sent to the 3070 (no GPU used).
