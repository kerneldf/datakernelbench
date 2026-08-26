Wait, if `counts_ptr` is `int32*`, and `group_id` is `int64`, we can use `counts_ptr + group_id`.
In Triton, pointer arithmetic with `int64` offsets is completely normal and preferred.
Is it safe to add `1` (which is literal, defaults to `int32`)? Yes.
Let's verify what happens if `group_id` is `int64`. Triton handles 64-bit pointer arithmetic gracefully.
Wait, let's look at `curr // multiplier`. If `curr` is `int64` and `multiplier` is passed as an `int`, does it work? Yes.

Is there any edge case?
What if `num_elements == 0`?
The Python code checks `if sorted_comp.numel() > 0:` so the kernel is not launched for 0 elements.

Let's trace the full Python code to make sure we replace the reference properly.
The reference uses `def _query_core(...)` and `def run_query(...)`.
We can keep `run_query` mostly the same, replacing the eager Torch `_query_core` with our Triton launcher.
