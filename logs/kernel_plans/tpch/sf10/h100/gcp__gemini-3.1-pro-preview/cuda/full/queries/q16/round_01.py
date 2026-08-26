This is also correct.

    Let's confirm the `sizes` argument type in `run_query`.
    The reference specifies `sizes: tuple[int, ...] = (49, 14, 23, 45, 19, 3, 36, 9)`.
    So passing it to `cudf.Series(list(sizes), dtype="int32")` is correct.

    One minor improvement: when filtering `df_part`, it's generally faster to filter in steps if it's very selective, but `part_mask` does all 3 at once. That's fine.
