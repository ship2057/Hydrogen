"""Template families part B: arrays, math, matrices, grids, dates, stacks."""
from task_templates import spec, arg_expr, finalize, rand_ints, seq_cases, compile_ref


def fam_sliding(rng):
    out = []
    arrs = ["[1, 2, 3, 4, 5]", "[5, 1, -2, 3, 7, 1]", "[2, 2, 2, 2]", "[-5, -1, -3]", "[1, 3, 2, 5, 4, 6, 8]", "[0, 0, 0, 1]", "[10, 1, 1, 1, 10]"]
    for k in (2, 3):
        fn = "max_window_sum_%d" % k
        ref = "def %s(nums):\n    if len(nums) < %d:\n        return None\n    cur = sum(nums[:%d])\n    best = cur\n    for i in range(%d, len(nums)):\n        cur += nums[i] - nums[i - %d]\n        best = max(best, cur)\n    return best\n" % (fn, k, k, k, k)
        desc = "Write a function `%s(nums)` that returns the maximum sum of any contiguous subarray of `nums` with length exactly %d, or None if `nums` has fewer than %d elements." % (fn, k, k)
        p, q = [(eval(x),) for x in arrs[:2]], [(eval(x),) for x in arrs[2:]]
        out.append(spec("sliding_window", "Max window sum of length %d" % k, fn, desc, ref, p, q))
    fn = "count_windows_at_least"
    ref = "def count_windows_at_least(nums, k, threshold):\n    count = 0\n    cur = sum(nums[:k])\n    if cur >= threshold:\n        count += 1\n    for i in range(k, len(nums)):\n        cur += nums[i] - nums[i - k]\n        if cur >= threshold:\n            count += 1\n    return count\n"
    desc = "Write a function `count_windows_at_least(nums, k, threshold)` that counts how many contiguous windows of length exactly `k` in `nums` have a sum greater than or equal to `threshold`. Return 0 when `k <= 0` or `k > len(nums)`."
    cases = [([1, 2, 3, 4, 5], 2, 7), ([1, 1, 1, 1], 3, 3), ([5, 1, 2], 2, 100), ([], 1, 0), ([4, 4, 4, 4], 2, 8), ([-1, -2, -3, 0], 2, -3), ([9, 0, 9], 1, 9)]
    out.append(spec("sliding_window", "Count windows above threshold", fn, desc, ref, cases[:2], cases[2:]))
    fn = "min_window_sum"
    ref = "def min_window_sum(nums, k):\n    best = None\n    cur = 0\n    for i, x in enumerate(nums):\n        cur += x\n        if i >= k:\n            cur -= nums[i - k]\n        if i >= k - 1:\n            best = cur if best is None else min(best, cur)\n    return best\n"
    desc = "Write a function `min_window_sum(nums, k)` that returns the minimum sum of any contiguous subarray of `nums` with length exactly `k`, or None if `nums` has fewer than `k` elements."
    cases = [([3, 1, 4, 1, 5], 2), ([2, 2, 2], 3), ([1], 2), ([5, -1, 5, -1], 2), ([10, 20, 30], 1), ([], 2), ([-4, -2, -9, 1], 3)]
    out.append(spec("sliding_window", "Min window sum", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_prefix(rng):
    out = []
    fn = "range_sum"
    ref = "def range_sum(nums, left, right):\n    return sum(nums[left:right + 1])\n"
    desc = "Write a function `range_sum(nums, left, right)` that returns the sum of `nums[left:right+1]` (both endpoints inclusive). Indices are always valid with 0 <= left <= right < len(nums)."
    cases = [([1, 2, 3, 4, 5], 1, 3), ([5], 0, 0), ([-1, 0, 1, 2], 0, 3), ([10, 20, 30], 2, 2), ([2, 4, 6, 8], 1, 2), ([], 0, -1)]
    out.append(spec("prefix", "Inclusive range sum", fn, desc, ref, cases[:2], cases[2:]))
    fn = "equilibrium_index"
    ref = "def equilibrium_index(nums):\n    total = sum(nums)\n    left = 0\n    for i, x in enumerate(nums):\n        if left == total - left - x:\n            return i\n        left += x\n    return -1\n"
    desc = "Write a function `equilibrium_index(nums)` that returns the smallest index i such that the sum of elements strictly to the left of i equals the sum of elements strictly to the right of i, or -1 if no such index exists. An empty list returns -1."
    cases = [([1, 2, 3, 3],), ([1, 2, 3],), ([2, 1, -1],), ([0],), ([],), ([1, 1, 1, 1],), ([5, 2, 3, 0],)]
    out.append(spec("prefix", "Equilibrium index", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_prefix_positive"
    ref = "def count_prefix_positive(nums):\n    total = 0\n    count = 0\n    for x in nums:\n        total += x\n        if total > 0:\n            count += 1\n    return count\n"
    desc = "Write a function `count_prefix_positive(nums)` that returns how many non-empty prefixes of `nums` have a sum strictly greater than 0."
    cases = [([1, -2, 3, 1],), ([-1, -2],), ([0, 0, 1],), ([5, -5, 5],), ([],), ([-3, 6, -2, 1],), ([2, 2, -10],)]
    out.append(spec("prefix", "Count positive-sum prefixes", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_chunk_rotate(rng):
    out = []
    arrs = ["[1, 2, 3, 4, 5, 6, 7]", "[1, 2, 3, 4, 5]", "[9, 8, 7]", "[1]", "[]", "[1, 1, 2, 2, 3, 3, 4]"]
    fn = "chunk_list"
    ref = "def chunk_list(items, size):\n    if size <= 0:\n        return []\n    return [items[i:i + size] for i in range(0, len(items), size)]\n"
    desc = "Write a function `chunk_list(items, size)` that splits `items` into consecutive chunks of length `size`; the last chunk may be shorter. Return an empty list if `size <= 0` or `items` is empty."
    p = [(eval(arrs[0]), 3), (eval(arrs[1]), 2)]
    q = [(eval(x), k) for x in arrs[2:] for k in (2,)] + [(eval(arrs[0]), 1), (eval(arrs[1]), 5), (eval(arrs[0]), 0), (eval(arrs[1]), 10)]
    out.append(spec("chunk_rotate", "Split list into chunks", fn, desc, ref, p, q))
    for direction in ("left", "right"):
        fn = "rotate_%s" % direction
        if direction == "left":
            ref = "def rotate_left(items, k):\n    if not items:\n        return []\n    k = k %% len(items)\n    return items[k:] + items[:k]\n"
            desc = "Write a function `rotate_left(items, k)` that returns a new list with the elements of `items` rotated to the left by `k` positions (k may be 0 or larger than the list length). An empty list returns []. Do not modify the input."
        else:
            ref = "def rotate_right(items, k):\n    if not items:\n        return []\n    k = k %% len(items)\n    return items[-k:] + items[:-k] if k else list(items)\n"
            desc = "Write a function `rotate_right(items, k)` that returns a new list with the elements of `items` rotated to the right by `k` positions (k may be 0 or larger than the list length). An empty list returns []. Do not modify the input."
        ref = ref.replace("%%", "%")
        p = [(eval(arrs[0]), 2), (eval(arrs[1]), 1)]
        q = [(eval(x), k) for x in arrs[2:] for k in (2,)] + [(eval(arrs[0]), 7), (eval(arrs[1]), 0), (eval(arrs[0]), 9)]
        out.append(spec("chunk_rotate", "Rotate %s" % direction, fn, desc, ref, p, q))
    fn = "split_even_odd"
    ref = "def split_even_odd(nums):\n    return [x for x in nums if x %% 2 == 0], [x for x in nums if x %% 2 != 0]\n".replace("%%", "%")
    desc = "Write a function `split_even_odd(nums)` that returns a tuple `(evens, odds)` where `evens` contains the even values of `nums` and `odds` the odd values, each preserving their original order."
    p = [(eval(arrs[0]),), (eval(arrs[1]),)]
    q = [(eval(x),) for x in arrs[2:]]
    out.append(spec("chunk_rotate", "Split even and odd", fn, desc, ref, p, q))
    return out


def fam_intervals(rng):
    out = []
    fn = "merge_intervals"
    ref = "def merge_intervals(intervals):\n    out = []\n    for start, end in sorted(intervals):\n        if out and start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, end])\n    return [tuple(x) for x in out]\n"
    desc = "Write a function `merge_intervals(intervals)` that takes a list of [start, end] closed intervals and returns a sorted list of tuples (start, end) with all overlapping or touching intervals merged. Touching means the next start is <= the current end."
    cases = [([[1, 3], [2, 6], [8, 10], [15, 18]],), ([[1, 4], [4, 5]],), ([],), ([[5, 7]],), ([[1, 10], [2, 3], [4, 5]],), ([[3, 4], [1, 2]],), ([[1, 2], [3, 4], [5, 6]],)]
    out.append(spec("intervals", "Merge intervals", fn, desc, ref, cases[:2], cases[2:]))
    fn = "total_covered"
    ref = "def total_covered(intervals):\n    total = 0\n    cur_start = None\n    cur_end = None\n    for start, end in sorted(intervals):\n        if cur_end is None or start > cur_end:\n            if cur_end is not None:\n                total += cur_end - cur_start\n            cur_start, cur_end = start, end\n        else:\n            cur_end = max(cur_end, end)\n    if cur_end is not None:\n        total += cur_end - cur_start\n    return total\n"
    desc = "Write a function `total_covered(intervals)` that returns the total length covered by a list of closed integer intervals [start, end] after merging overlaps. Each interval [a, b] contributes b - a to the length, not b - a + 1."
    cases = [([[1, 3], [2, 6], [8, 10]],), ([[0, 5], [5, 10]],), ([],), ([[4, 4]],), ([[1, 2], [10, 12]],), ([[-5, -2], [-3, 0]],), ([[1, 5], [2, 3], [9, 10]],)]
    out.append(spec("intervals", "Total covered length", fn, desc, ref, cases[:2], cases[2:]))
    fn = "max_non_overlapping"
    ref = "def max_non_overlapping(intervals):\n    count = 0\n    last_end = None\n    for start, end in sorted(intervals, key=lambda x: x[1]):\n        if last_end is None or start >= last_end:\n            count += 1\n            last_end = end\n    return count\n"
    desc = "Write a function `max_non_overlapping(intervals)` that returns the maximum number of intervals from `intervals` (list of [start, end] with start < end) that can be selected so that no two overlap. Intervals that only touch at an endpoint (start == previous end) are allowed."
    cases = [([[1, 3], [2, 4], [3, 5]],), ([[1, 2], [3, 4], [2, 3]],), ([],), ([[1, 10]],), ([[5, 6], [1, 2], [3, 4]],), ([[1, 4], [2, 3], [3, 5], [6, 7]],), ([[0, 1], [0, 1], [0, 1]],)]
    out.append(spec("intervals", "Max non-overlapping intervals", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_two_sum(rng):
    out = []
    fn = "has_pair_sum"
    ref = "def has_pair_sum(nums, target):\n    seen = set()\n    for x in nums:\n        if target - x in seen:\n            return True\n        seen.add(x)\n    return False\n"
    desc = "Write a function `has_pair_sum(nums, target)` that returns True if there are two distinct indices i != j in `nums` with nums[i] + nums[j] == target, else False."
    cases = [([2, 7, 11, 15], 9), ([3, 2, 4], 6), ([3, 3], 6), ([1, 2, 3], 7), ([], 0), ([0, 5, 2], 5), ([-3, 4, 3, 90], 0), ([1], 2)]
    out.append(spec("two_sum", "Pair sum existence", fn, desc, ref, cases[:2], cases[2:]))
    fn = "two_sum_indices"
    ref = "def two_sum_indices(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        if x not in seen:\n            seen[x] = i\n    return []\n"
    desc = "Write a function `two_sum_indices(nums, target)` that returns the indices [i, j] with i < j of the first pair (scanning left to right) such that nums[i] + nums[j] == target. If no such pair exists, return an empty list. Do not use the same index twice."
    cases = [([2, 7, 11, 15], 9), ([3, 2, 4], 6), ([3, 3], 6), ([1, 2, 3], 7), ([], 0), ([0, 5, 2], 5), ([-3, 4, 3, 90], 0), ([1], 2)]
    out.append(spec("two_sum", "Pair indices", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_pairs_sum"
    ref = "def count_pairs_sum(nums, target):\n    count = 0\n    seen = {}\n    for x in nums:\n        count += seen.get(target - x, 0)\n        seen[x] = seen.get(x, 0) + 1\n    return count\n"
    desc = "Write a function `count_pairs_sum(nums, target)` that returns the number of index pairs i < j with nums[i] + nums[j] == target."
    cases = [([1, 5, 7, -1, 5], 6), ([1, 1, 1], 2), ([3, 3, 3, 3], 6), ([1, 2, 3], 10), ([], 0), ([0, 0, 0], 0), ([-2, 2, 0, 4], 2)]
    out.append(spec("two_sum", "Count pairs with sum", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_top_k(rng):
    out = []
    fn = "top_k_freq"
    ref = "def top_k_freq(words, k):\n    counts = {}\n    for w in words:\n        counts[w] = counts.get(w, 0) + 1\n    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n    return [w for w, _ in ranked[:k]]\n"
    desc = "Write a function `top_k_freq(words, k)` that returns the first `k` words ordered by decreasing frequency; ties are broken alphabetically (ascending). Return all words if k exceeds the number of distinct words, and [] if k <= 0."
    cases = [(["a", "b", "a", "c", "b", "a"], 2), (["x", "y", "z"], 5), ([], 3), (["b", "a", "b", "a", "c"], 3), (["solo"], 1), (["z", "y", "z", "y", "x"], 4), (["a", "b", "a", "b"], 2), (["m", "n", "m", "n", "o"], 0)]
    out.append(spec("top_k", "Top-k frequent words", fn, desc, ref, cases[:2], cases[2:]))
    fn = "kth_largest"
    ref = "def kth_largest(nums, k):\n    return sorted(nums, reverse=True)[k - 1]\n"
    desc = "Write a function `kth_largest(nums, k)` that returns the k-th largest element of `nums` counting duplicates (k is 1-based and always valid: 1 <= k <= len(nums))."
    cases = [([3, 2, 1, 5, 6, 4], 2), ([3, 2, 3, 1, 2, 4, 5, 5, 6], 4), ([7], 1), ([1, 2, 3, 4], 4), ([5, 5, 5], 2), ([-1, -2, -3], 2), ([10, 9, 8], 1)]
    out.append(spec("top_k", "K-th largest element", fn, desc, ref, cases[:2], cases[2:]))
    fn = "most_common_char"
    ref = "def most_common_char(s):\n    s = s.lower()\n    best = None\n    for ch in sorted(set(s)):\n        if ch.isalpha() and (best is None or s.count(ch) > s.count(best)):\n            best = ch\n    return best\n"
    desc = "Write a function `most_common_char(s)` that returns the lowercase letter that occurs most often in `s` (case-insensitive), breaking ties alphabetically. If `s` contains no letters, return None."
    cases = [("abracadabra",), ("aabbcc",), ("",), ("123!!!",), ("Zebra zoo",), ("Hello World",), ("mississippi",), ("XYZ xyz",)]
    out.append(spec("top_k", "Most common letter", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_matrix(rng):
    out = []
    mats = ["[[1, 2], [3, 4]]", "[[1, 2, 3], [4, 5, 6]]", "[[1, 2, 3], [4, 5, 6], [7, 8, 9]]", "[[5]]", "[[1, 2, 3, 4], [5, 6, 7, 8]]"]
    fn = "transpose"
    ref = "def transpose(matrix):\n    if not matrix:\n        return []\n    return [list(row) for row in zip(*matrix)]\n"
    desc = "Write a function `transpose(matrix)` that returns the transpose of a rectangular matrix given as a list of row lists. Return [] for an empty matrix."
    out.append(spec("matrix", "Matrix transpose", fn, desc, ref, [(eval(x),) for x in mats[:2]], [(eval(x),) for x in mats[2:]]))
    fn = "rotate_90_clockwise"
    ref = "def rotate_90_clockwise(matrix):\n    n = len(matrix)\n    return [[matrix[n - 1 - c][r] for c in range(n)] for r in range(n)]\n"
    desc = "Write a function `rotate_90_clockwise(matrix)` that rotates a square n x n matrix 90 degrees clockwise and returns the new matrix without modifying the input. An empty matrix returns []."
    out.append(spec("matrix", "Rotate square matrix 90 degrees", fn, desc, ref, [(eval("[[1, 2], [3, 4]]"),), (eval("[[1, 2, 3], [4, 5, 6], [7, 8, 9]]"),)], [(eval("[[5]]"),), (eval("[]"),), (eval("[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]"),)]))
    fn = "diagonal_sum"
    ref = "def diagonal_sum(matrix):\n    n = len(matrix)\n    return sum(matrix[i][i] for i in range(n)) + sum(matrix[i][n - 1 - i] for i in range(n)) - (matrix[n // 2][n // 2] if n %% 2 == 1 else 0)\n".replace("%%", "%")
    desc = "Write a function `diagonal_sum(matrix)` that returns the sum of the elements on the main diagonal and the anti-diagonal of a square matrix. The center element of an odd-sized matrix is counted only once. Return 0 for an empty matrix."
    cases = [([[1, 2, 3], [4, 5, 6], [7, 8, 9]],), ([[1, 2], [3, 4]],), ([[5]],), ([],), ([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],)]
    out.append(spec("matrix", "Diagonal sum", fn, desc, ref, cases[:2], cases[2:]))
    fn = "border_sum"
    ref = "def border_sum(matrix):\n    if not matrix or not matrix[0]:\n        return 0\n    rows = len(matrix)\n    cols = len(matrix[0])\n    total = 0\n    for r in range(rows):\n        for c in range(cols):\n            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:\n                total += matrix[r][c]\n    return total\n"
    desc = "Write a function `border_sum(matrix)` that returns the sum of all elements on the outer border (first row, last row, first column, last column) of a rectangular matrix. Count corner elements only once. Return 0 for an empty matrix."
    out.append(spec("matrix", "Border sum", fn, desc, ref, [(eval(x),) for x in mats[:2]], [(eval(x),) for x in mats[2:]] + [(eval("[]"),)]))
    fn = "row_maxima"
    ref = "def row_maxima(matrix):\n    return [max(row) for row in matrix]\n"
    desc = "Write a function `row_maxima(matrix)` that returns a list containing the maximum value of each row of a non-empty rectangular matrix with non-empty rows."
    out.append(spec("matrix", "Row maxima", fn, desc, ref, [(eval(x),) for x in mats[:2]], [(eval(x),) for x in mats[2:]]))
    return out


def fam_grid(rng):
    out = []
    fn = "count_paths"
    ref = "def count_paths(rows, cols):\n    dp = [1] * cols\n    for _ in range(rows - 1):\n        for c in range(1, cols):\n            dp[c] += dp[c - 1]\n    return dp[-1] if rows > 0 and cols > 0 else 0\n"
    desc = "Write a function `count_paths(rows, cols)` that returns the number of monotonic paths from the top-left to the bottom-right corner of a rows x cols grid when only moving right or down. Return 0 if rows <= 0 or cols <= 0."
    cases = [(3, 3), (2, 2), (1, 5), (4, 5), (0, 3), (1, 1), (3, 7)]
    out.append(spec("grid", "Count monotonic grid paths", fn, desc, ref, cases[:2], cases[2:]))
    fn = "simulate_moves"
    ref = "def simulate_moves(moves):\n    x = y = 0\n    for m in moves:\n        if m == 'U':\n            y += 1\n        elif m == 'D':\n            y -= 1\n        elif m == 'R':\n            x += 1\n        elif m == 'L':\n            x -= 1\n    return (x, y)\n"
    desc = "Write a function `simulate_moves(moves)` that starts at (0, 0) and applies each character in the string `moves`: 'U' adds (0, 1), 'D' adds (0, -1), 'R' adds (1, 0), 'L' adds (-1, 0). Return the final position as a tuple (x, y); ignore any other characters."
    cases = [("UURR",), ("UDLR",), ("",), ("LLDD",), ("UUU",), ("RDLU",), ("XXR",)]
    out.append(spec("grid", "Simulate robot moves", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_islands"
    ref = "def count_islands(grid):\n    if not grid:\n        return 0\n    rows, cols = len(grid), len(grid[0])\n    seen = set()\n    count = 0\n    for r in range(rows):\n        for c in range(cols):\n            if grid[r][c] == 1 and (r, c) not in seen:\n                count += 1\n                stack = [(r, c)]\n                seen.add((r, c))\n                while stack:\n                    x, y = stack.pop()\n                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n                        nx, ny = x + dx, y + dy\n                        if 0 <= nx < rows and 0 <= ny < cols and grid[nx][ny] == 1 and (nx, ny) not in seen:\n                            seen.add((nx, ny))\n                            stack.append((nx, ny))\n    return count\n"
    desc = "Write a function `count_islands(grid)` that counts connected groups of 1s in a 2D grid where cells are connected horizontally or vertically (not diagonally). 0s are water. Return 0 for an empty grid."
    cases = [([[1, 1, 0], [0, 1, 0], [0, 0, 1]],), ([[1, 0, 1], [0, 0, 0], [1, 0, 1]],), ([],), ([[0, 0], [0, 0]],), ([[1, 1, 1], [1, 1, 1]],), ([[1, 0, 0], [0, 1, 0], [0, 0, 1]],)]
    out.append(spec("grid", "Count islands", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_binary_search(rng):
    out = []
    fn = "lower_bound"
    ref = "def lower_bound(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n"
    desc = "Write a function `lower_bound(nums, target)` that returns the index of the first element in sorted list `nums` that is greater than or equal to `target`, or len(nums) if no such element exists. Use binary search (O(log n))."
    cases = [([1, 3, 5, 7], 5), ([1, 2, 2, 2, 4], 2), ([1, 3, 5], 0), ([1, 3, 5], 6), ([], 4), ([2, 2, 2], 1), ([2, 2, 2], 3)]
    out.append(spec("binary_search", "Lower bound", fn, desc, ref, cases[:2], cases[2:]))
    fn = "insert_position"
    ref = "def insert_position(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n"
    desc = "Write a function `insert_position(nums, target)` that returns the index where `target` should be inserted into sorted list `nums` to keep it sorted; if `target` already exists, return the index of its first occurrence. Use O(log n) time."
    cases = [([1, 3, 5, 6], 5), ([1, 3, 5, 6], 2), ([1, 3, 5, 6], 7), ([1, 3, 5, 6], 0), ([], 5), ([2, 2, 3], 2), ([2, 4, 6], 4)]
    out.append(spec("binary_search", "Insert position", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_le"
    ref = "def count_le(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] <= target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n"
    desc = "Write a function `count_le(nums, target)` that returns how many elements of sorted list `nums` are less than or equal to `target`, in O(log n) time."
    cases = [([1, 3, 5, 7], 5), ([1, 2, 2, 2, 4], 2), ([1, 3, 5], 0), ([1, 3, 5], 9), ([], 1), ([-5, -3, 0], -4), ([2, 2, 2], 2)]
    out.append(spec("binary_search", "Count elements <= target", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_primes(rng):
    out = []
    fn = "is_prime"
    ref = "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n %% i == 0:\n            return False\n        i += 1\n    return True\n".replace("%%", "%")
    desc = "Write a function `is_prime(n)` that returns True if the integer `n` is prime and False otherwise. Numbers less than 2 are not prime."
    cases = [(2,), (3,), (1,), (4,), (17,), (25,), (0,), (-7,), (97,), (91,)]
    out.append(spec("primes", "Primality test", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_primes"
    ref = "def count_primes(n):\n    def is_p(x):\n        if x < 2:\n            return False\n        i = 2\n        while i * i <= x:\n            if x %% i == 0:\n                return False\n            i += 1\n        return True\n    return sum(1 for x in range(2, n + 1) if is_p(x))\n".replace("%%", "%")
    desc = "Write a function `count_primes(n)` that returns the number of prime numbers less than or equal to `n`. Return 0 for n < 2."
    cases = [(10,), (2,), (1,), (30,), (100,), (0,), (19,), (50,)]
    out.append(spec("primes", "Count primes up to n", fn, desc, ref, cases[:2], cases[2:]))
    fn = "prime_factors"
    ref = "def prime_factors(n):\n    out = []\n    d = 2\n    while d * d <= n:\n        while n %% d == 0:\n            out.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        out.append(n)\n    return out\n".replace("%%", "%")
    desc = "Write a function `prime_factors(n)` that returns the list of prime factors of integer n >= 2 in non-decreasing order, with multiplicity (for example 12 gives [2, 2, 3])."
    cases = [(12,), (7,), (1,), (100,), (97,), (360,), (49,), (1024,)]
    out.append(spec("primes", "Prime factorization", fn, desc, ref, cases[:2], cases[2:]))
    fn = "next_prime"
    ref = "def next_prime(n):\n    def is_p(x):\n        if x < 2:\n            return False\n        i = 2\n        while i * i <= x:\n            if x %% i == 0:\n                return False\n            i += 1\n        return True\n    x = n + 1\n    while not is_p(x):\n        x += 1\n    return x\n".replace("%%", "%")
    desc = "Write a function `next_prime(n)` that returns the smallest prime number strictly greater than the non-negative integer `n`."
    cases = [(10,), (0,), (1,), (2,), (13,), (100,), (7,), (30,)]
    out.append(spec("primes", "Next prime", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_gcd(rng):
    out = []
    fn = "gcd"
    ref = "def gcd(a, b):\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a %% b\n    return a\n".replace("%%", "%")
    desc = "Write a function `gcd(a, b)` that returns the greatest common divisor of integers `a` and `b` using the Euclidean algorithm. Handle negative inputs by using their absolute values, and return 0 when both are 0."
    cases = [(12, 18), (48, 18), (7, 13), (0, 5), (0, 0), (-12, 8), (100, 75), (17, 17)]
    out.append(spec("gcd", "Greatest common divisor", fn, desc, ref, cases[:2], cases[2:]))
    fn = "lcm"
    ref = "def lcm(a, b):\n    if a == 0 or b == 0:\n        return 0\n    x, y = abs(a), abs(b)\n    while y:\n        x, y = y, x %% y\n    return abs(a * b) // x\n".replace("%%", "%")
    desc = "Write a function `lcm(a, b)` that returns the least common multiple of integers `a` and `b` (using absolute values); return 0 if either argument is 0."
    cases = [(4, 6), (21, 6), (5, 7), (0, 3), (-4, 6), (12, 18), (1, 9), (8, 8)]
    out.append(spec("gcd", "Least common multiple", fn, desc, ref, cases[:2], cases[2:]))
    fn = "reduce_fraction"
    ref = "def reduce_fraction(num, den):\n    if den == 0:\n        return (num, 0)\n    a, b = abs(num), abs(den)\n    while b:\n        a, b = b, a %% b\n    g = a or 1\n    num, den = num // g, den // g\n    if den < 0:\n        num, den = -num, -den\n    return (num, den)\n".replace("%%", "%")
    desc = "Write a function `reduce_fraction(num, den)` that returns the reduced fraction as a tuple (numerator, denominator). The denominator should be positive; if den is 0 return (num, 0); if num is 0 return (0, 1)."
    cases = [(6, 8), (10, 5), (0, 7), (-4, 6), (3, -9), (7, 0), (12, 18), (-5, -10)]
    out.append(spec("gcd", "Reduce a fraction", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_fib(rng):
    out = []
    fn = "fib"
    ref = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    desc = "Write a function `fib(n)` that returns the n-th Fibonacci number with fib(0) == 0 and fib(1) == 1, for 0 <= n <= 30."
    cases = [(0,), (1,), (2,), (5,), (10,), (15,), (20,), (30,)]
    out.append(spec("fib", "Nth Fibonacci number", fn, desc, ref, cases[:2], cases[2:]))
    fn = "fib_list"
    ref = "def fib_list(n):\n    out = []\n    a, b = 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n"
    desc = "Write a function `fib_list(n)` that returns a list of the first `n` Fibonacci numbers starting with 0, 1 (for n = 5: [0, 1, 1, 2, 3]). Return [] for n <= 0."
    cases = [(5,), (1,), (0,), (2,), (10,), (-3,), (7,), (8,)]
    out.append(spec("fib", "First n Fibonacci numbers", fn, desc, ref, cases[:2], cases[2:]))
    fn = "sum_even_fib"
    ref = "def sum_even_fib(limit):\n    total = 0\n    a, b = 1, 2\n    while a <= limit:\n        if a %% 2 == 0:\n            total += a\n        a, b = b, a + b\n    return total\n".replace("%%", "%")
    desc = "Write a function `sum_even_fib(limit)` that returns the sum of all even Fibonacci numbers not exceeding `limit` (the sequence starts 1, 2, 3, 5, 8, ...). Return 0 if limit < 2."
    cases = [(10,), (100,), (1,), (2,), (1000,), (0,), (8,), (4000000,)]
    out.append(spec("fib", "Sum of even Fibonacci numbers", fn, desc, ref, cases[:2], cases[2:]))
    fn = "tribonacci"
    ref = "def tribonacci(n):\n    a, b, c = 0, 0, 1\n    for _ in range(n):\n        a, b, c = b, c, a + b + c\n    return a\n"
    desc = "Write a function `tribonacci(n)` that returns the n-th term of the sequence starting 0, 0, 1 where each next term is the sum of the previous three: T(0)=0, T(1)=0, T(2)=1, T(3)=1, T(4)=2."
    cases = [(0,), (1,), (2,), (3,), (4,), (7,), (10,), (15,)]
    out.append(spec("fib", "Tribonacci number", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_roman(rng):
    out = []
    fn = "roman_to_int"
    ref = "def roman_to_int(s):\n    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n    total = 0\n    prev = 0\n    for ch in reversed(s):\n        v = vals[ch]\n        if v < prev:\n            total -= v\n        else:\n            total += v\n            prev = v\n    return total\n"
    desc = "Write a function `roman_to_int(s)` that converts a valid uppercase Roman numeral string (using I, V, X, L, C, D, M with standard subtractive notation) to its integer value."
    cases = [("III",), ("IV",), ("IX",), ("LVIII",), ("MCMXCIV",), ("XL",), ("CD",), ("MMXXIV",)]
    out.append(spec("roman", "Roman numeral to integer", fn, desc, ref, cases[:2], cases[2:]))
    fn = "int_to_roman"
    ref = "def int_to_roman(n):\n    vals = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n    out = []\n    for v, sym in vals:\n        while n >= v:\n            out.append(sym)\n            n -= v\n    return ''.join(out)\n"
    desc = "Write a function `int_to_roman(n)` that converts an integer 1 <= n <= 3999 to its standard uppercase Roman numeral representation using subtractive notation (4 -> IV, 9 -> IX, 40 -> XL, ...)."
    cases = [(3,), (4,), (9,), (58,), (1994,), (2024,), (40,), (3999,)]
    out.append(spec("roman", "Integer to Roman numeral", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_dates(rng):
    out = []
    fn = "days_between"
    ref = "from datetime import date\n\ndef days_between(start, end):\n    y1, m1, d1 = map(int, start.split('-'))\n    y2, m2, d2 = map(int, end.split('-'))\n    return (date(y2, m2, d2) - date(y1, m1, d1)).days\n"
    desc = "Write a function `days_between(start, end)` that takes two ISO date strings 'YYYY-MM-DD' and returns the signed number of days from `start` to `end` (end minus start). You may use the standard library `datetime` module."
    cases = [("2024-01-01", "2024-01-10"), ("2023-12-31", "2024-01-01"), ("2024-03-01", "2024-02-01"), ("2024-02-28", "2024-03-01"), ("2020-02-28", "2020-03-01"), ("2024-01-01", "2024-01-01"), ("2024-01-01", "2025-01-01")]
    out.append(spec("dates", "Days between ISO dates", fn, desc, ref, cases[:2], cases[2:]))
    fn = "add_days"
    ref = "from datetime import date, timedelta\n\ndef add_days(iso_date, days):\n    y, m, d = map(int, iso_date.split('-'))\n    return (date(y, m, d) + timedelta(days=days)).isoformat()\n"
    desc = "Write a function `add_days(iso_date, days)` that adds an integer number of days (may be negative) to an ISO date string 'YYYY-MM-DD' and returns the resulting date as an ISO string. You may use the standard library `datetime` module."
    cases = [("2024-01-01", 10), ("2024-12-31", 1), ("2024-03-01", -1), ("2024-02-28", 1), ("2023-12-31", 1), ("2024-01-01", 0), ("2024-01-01", 366)]
    out.append(spec("dates", "Add days to a date", fn, desc, ref, cases[:2], cases[2:]))
    fn = "is_leap_year"
    ref = "def is_leap_year(year):\n    return year %% 4 == 0 and (year %% 100 != 0 or year %% 400 == 0)\n".replace("%%", "%")
    desc = "Write a function `is_leap_year(year)` that returns True if `year` is a leap year in the Gregorian calendar and False otherwise."
    cases = [(2024,), (2023,), (1900,), (2000,), (2100,), (2400,), (2020,), (2019,)]
    out.append(spec("dates", "Leap year check", fn, desc, ref, cases[:2], cases[2:]))
    fn = "weekday_name"
    ref = "from datetime import date\n\ndef weekday_name(iso_date):\n    y, m, d = map(int, iso_date.split('-'))\n    return date(y, m, d).strftime('%A')\n"
    desc = "Write a function `weekday_name(iso_date)` that returns the English name of the weekday (for example 'Monday') for an ISO date string 'YYYY-MM-DD'."
    cases = [("2024-01-01",), ("2024-01-02",), ("2024-02-29",), ("2000-01-01",), ("2023-12-31",), ("2024-07-04",), ("2026-12-20",)]
    out.append(spec("dates", "Weekday name", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_stacks(rng):
    out = []
    fn = "is_balanced_parens"
    ref = "def is_balanced_parens(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0\n"
    desc = "Write a function `is_balanced_parens(s)` that returns True if the parentheses in string `s` are balanced and properly nested, else False. Other characters are ignored."
    cases = [("(())",), ("()()",), ("(()",), (")(",), ("",), ("a(b)c)",), ("((()))",), ("())(" ,)]
    out.append(spec("stacks", "Balanced parentheses", fn, desc, ref, cases[:2], cases[2:]))
    fn = "is_balanced_brackets"
    ref = "def is_balanced_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in ')]}':\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n"
    desc = "Write a function `is_balanced_brackets(s)` that returns True if all brackets (), [] and {} in `s` are balanced and correctly nested, ignoring other characters."
    cases = [("([{}])",), ("([)]",), ("",), ("(((",), ("a[b]{c}",), ("]",), ("{[()]}",), ("{}[]()",)]
    out.append(spec("stacks", "Balanced mixed brackets", fn, desc, ref, cases[:2], cases[2:]))
    fn = "simplify_path"
    ref = "def simplify_path(path):\n    stack = []\n    for part in path.split('/'):\n        if part == '' or part == '.':\n            continue\n        if part == '..':\n            if stack:\n                stack.pop()\n        else:\n            stack.append(part)\n    return '/' + '/'.join(stack)\n"
    desc = "Write a function `simplify_path(path)` that simplifies an absolute Unix-like path: '.' segments are removed, '..' removes the previous segment (but never goes above root), repeated slashes collapse, and the result starts with '/' (root is '/')."
    cases = [("/a/./b/../../c/",), ("/../",), ("/home//foo/",), ("/",), ("/a/b/c",), ("/a/../../b",), ("/././",), ("/x/y/../z/",)]
    out.append(spec("stacks", "Simplify Unix path", fn, desc, ref, cases[:2], cases[2:]))
    fn = "remove_adjacent_duplicates"
    ref = "def remove_adjacent_duplicates(s):\n    out = []\n    for ch in s:\n        if not out or out[-1] != ch:\n            out.append(ch)\n    return ''.join(out)\n"
    desc = "Write a function `remove_adjacent_duplicates(s)` that repeatedly removes adjacent duplicate characters so that no two equal adjacent characters remain, returning the resulting string. For example 'abbaca' becomes 'ca'."
    cases = [("abbaca",), ("azxxzy",), ("",), ("aaaa",), ("abba",), ("abcabc",), ("aabbaa",), ("xyz",)]
    out.append(spec("stacks", "Remove adjacent duplicates", fn, desc, ref, cases[:2], cases[2:]))
    fn = "backspace_compare"
    ref = "def backspace_compare(s, t):\n    def build(x):\n        out = []\n        for ch in x:\n            if ch == '#':\n                if out:\n                    out.pop()\n            else:\n                out.append(ch)\n        return ''.join(out)\n    return build(s) == build(t)\n"
    desc = "Write a function `backspace_compare(s, t)` that returns True if strings `s` and `t` are equal after applying backspace characters '#' (each '#' deletes the preceding character if any)."
    cases = [("ab#c", "ad#c"), ("a#c", "b"), ("", ""), ("a##b", "b"), ("abc#", "ab"), ("###", ""), ("a#b#c", "c")]
    out.append(spec("stacks", "Backspace string compare", fn, desc, ref, cases[:2], cases[2:]))
    return out
