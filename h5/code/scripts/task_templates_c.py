"""Template families part C: simulation, parsing, validation, DP, graphs."""
from task_templates import spec


def fam_ledger(rng):
    out = []
    fn = "apply_transactions"
    ref = "def apply_transactions(balance, transactions):\n    for kind, amount in transactions:\n        if kind == 'deposit':\n            balance += amount\n        elif kind == 'withdraw':\n            balance -= amount\n    return balance\n"
    desc = "Write a function `apply_transactions(balance, transactions)` that starts from an integer `balance` and applies a list of (kind, amount) pairs in order. 'deposit' adds amount, 'withdraw' subtracts amount (even if the balance becomes negative); other kinds are ignored. Return the final balance."
    cases = [(100, [("deposit", 50), ("withdraw", 30)]), (0, [("withdraw", 20)]), (50, []), (10, [("deposit", 5), ("transfer", 9), ("withdraw", 1)]), (-5, [("deposit", 5)]), (0, [("deposit", 0)])]
    out.append(spec("ledger", "Apply account transactions", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_overdrafts"
    ref = "def count_overdrafts(balance, transactions):\n    count = 0\n    for kind, amount in transactions:\n        if kind == 'deposit':\n            balance += amount\n        elif kind == 'withdraw':\n            balance -= amount\n            if balance < 0:\n                count += 1\n    return count\n"
    desc = "Write a function `count_overdrafts(balance, transactions)` that applies (kind, amount) transactions ('deposit' adds, 'withdraw' subtracts, others ignored) starting from `balance` and returns how many withdrawals leave the balance strictly negative."
    cases = [(100, [("withdraw", 60), ("withdraw", 60)]), (0, [("withdraw", 1)]), (50, []), (100, [("deposit", 10), ("withdraw", 110)]), (0, [("withdraw", 0)]), (5, [("withdraw", 5), ("withdraw", 1)])]
    out.append(spec("ledger", "Count overdrafts", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_inventory(rng):
    out = []
    fn = "update_stock"
    ref = "def update_stock(stock, changes):\n    out = dict(stock)\n    for name, delta in changes:\n        out[name] = out.get(name, 0) + delta\n    return out\n"
    desc = "Write a function `update_stock(stock, changes)` that returns a new dictionary after applying (item, delta) changes to the stock dictionary. Missing items start at 0; negative results are allowed; do not modify `stock`."
    cases = [({"apple": 5, "pear": 2}, [("apple", -2), ("banana", 3)]), ({"x": 0}, [("x", 4)]), ({}, [("k", 1), ("k", 2)]), ({"a": 1}, []), ({"b": 2}, [("b", -5)])]
    out.append(spec("inventory", "Update stock levels", fn, desc, ref, cases[:2], cases[2:]))
    fn = "low_stock_items"
    ref = "def low_stock_items(stock, threshold):\n    return sorted(k for k, v in stock.items() if v < threshold)\n"
    desc = "Write a function `low_stock_items(stock, threshold)` that returns the alphabetically sorted list of item names whose stock count is strictly less than `threshold`."
    cases = [({"apple": 5, "pear": 1, "kiwi": 0}, 3), ({"a": 1}, 2), ({}, 5), ({"a": 3, "b": 3}, 3), ({"z": 0, "a": 0, "m": 2}, 1), ({"x": 10}, 11)]
    out.append(spec("inventory", "Low stock items", fn, desc, ref, cases[:2], cases[2:]))
    fn = "total_units"
    ref = "def total_units(stock):\n    return sum(stock.values())\n"
    desc = "Write a function `total_units(stock)` that returns the sum of all integer stock counts in dictionary `stock`, or 0 for an empty dictionary."
    cases = [({"apple": 5, "pear": 2},), ({"x": 0},), ({},), ({"a": 1, "b": 2, "c": 3},), ({"neg": -1, "pos": 4},)]
    out.append(spec("inventory", "Total stock units", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_grades(rng):
    out = []
    fn = "average_score"
    ref = "def average_score(scores):\n    return round(sum(scores) / len(scores), 2) if scores else 0.0\n"
    desc = "Write a function `average_score(scores)` that returns the arithmetic mean of the numeric list `scores`, rounded to 2 decimal places. Return 0.0 for an empty list."
    cases = [([80, 90, 100],), ([70],), ([],), ([60, 75, 81, 90],), ([0, 0, 0],), ([100, 99],), ([55.5, 64.5],)]
    out.append(spec("grades", "Average score", fn, desc, ref, cases[:2], cases[2:]))
    fn = "pass_count"
    ref = "def pass_count(scores, threshold):\n    return sum(1 for s in scores if s >= threshold)\n"
    desc = "Write a function `pass_count(scores, threshold)` that returns how many scores in `scores` are greater than or equal to `threshold`."
    cases = [([80, 90, 59, 60], 60), ([50, 50], 51), ([], 60), ([100, 100], 100), ([0, 1, 2], 1), ([59, 60, 61], 60)]
    out.append(spec("grades", "Pass count", fn, desc, ref, cases[:2], cases[2:]))
    fn = "letter_grade"
    ref = "def letter_grade(score):\n    if score >= 90:\n        return 'A'\n    if score >= 80:\n        return 'B'\n    if score >= 70:\n        return 'C'\n    if score >= 60:\n        return 'D'\n    return 'F'\n"
    desc = "Write a function `letter_grade(score)` that maps a numeric score to a letter: 'A' for >= 90, 'B' for >= 80, 'C' for >= 70, 'D' for >= 60, otherwise 'F'."
    cases = [(95,), (90,), (89,), (80,), (70,), (60,), (59,), (0,), (100,)]
    out.append(spec("grades", "Letter grade", fn, desc, ref, cases[:2], cases[2:]))
    fn = "histogram_bins"
    ref = "def histogram_bins(scores, width):\n    out = {}\n    for s in scores:\n        b = s // width\n        out[b] = out.get(b, 0) + 1\n    return out\n"
    desc = "Write a function `histogram_bins(scores, width)` that groups non-negative integer scores into bins of size `width`: a score s belongs to bin s // width. Return a dictionary mapping each bin index that occurs to the number of scores in it."
    cases = [([85, 92, 78, 90, 61], 10), ([0, 9, 10], 10), ([], 5), ([50, 59], 20), ([100], 25), ([1, 2, 3, 4], 2)]
    out.append(spec("grades", "Score histogram bins", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_game_of_life(rng):
    out = []
    fn = "live_neighbors"
    ref = "def live_neighbors(grid, r, c):\n    count = 0\n    rows, cols = len(grid), len(grid[0])\n    for dr in (-1, 0, 1):\n        for dc in (-1, 0, 1):\n            if dr == 0 and dc == 0:\n                continue\n            nr, nc = r + dr, c + dc\n            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:\n                count += 1\n    return count\n"
    desc = "Write a function `live_neighbors(grid, r, c)` that returns the number of live cells (value 1) among the up to 8 neighbors of cell (r, c) in a 2D grid. The cell itself is not counted; neighbors outside the grid are ignored."
    cases = [([[1, 1, 0], [0, 1, 0], [0, 0, 1]], 1, 1), ([[0, 0, 0], [0, 1, 0], [0, 0, 0]], 0, 0), ([[1, 1], [1, 1]], 0, 0), ([[1, 0], [0, 0]], 0, 0), ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], 1, 1), ([[0, 1, 0], [0, 1, 0], [0, 1, 0]], 1, 1)]
    out.append(spec("game_of_life", "Count live neighbors", fn, desc, ref, cases[:2], cases[2:]))
    fn = "next_generation"
    ref = "def next_generation(grid):\n    rows, cols = len(grid), len(grid[0])\n    out = [[0] * cols for _ in range(rows)]\n    for r in range(rows):\n        for c in range(cols):\n            n = 0\n            for dr in (-1, 0, 1):\n                for dc in (-1, 0, 1):\n                    if dr == 0 and dc == 0:\n                        continue\n                    nr, nc = r + dr, c + dc\n                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:\n                        n += 1\n            out[r][c] = 1 if (grid[r][c] == 1 and n in (2, 3)) or (grid[r][c] == 0 and n == 3) else 0\n    return out\n"
    desc = "Write a function `next_generation(grid)` that computes one step of Conway's Game of Life on a 2D grid of 0s and 1s. Live cells with 2 or 3 live neighbors survive; dead cells with exactly 3 live neighbors become alive; all other cells die or stay dead. Neighbors are the 8 surrounding cells inside the grid. Return a new grid."
    cases = [([[0, 1, 0], [0, 1, 0], [0, 1, 0]],), ([[1, 1], [1, 1]],), ([[0, 0], [0, 0]],), ([[1, 0, 0], [0, 1, 0], [0, 0, 1]],), ([[1, 1, 0], [1, 0, 1], [0, 1, 0]],)]
    out.append(spec("game_of_life", "Game of Life step", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_state(rng):
    out = []
    fn = "traffic_next"
    ref = "def traffic_next(state):\n    order = ['green', 'yellow', 'red']\n    return order[(order.index(state) + 1) %% 3]\n".replace("%%", "%")
    desc = "Write a function `traffic_next(state)` that cycles a traffic light through 'green' -> 'yellow' -> 'red' -> 'green' and returns the next state. The input is always one of these three strings."
    cases = [("green",), ("yellow",), ("red",), ("green",), ("red",), ("yellow",)]
    out.append(spec("state", "Traffic light transition", fn, desc, ref, cases[:2], cases[2:]))
    fn = "vending_change"
    ref = "def vending_change(paid, price):\n    change = paid - price\n    coins = {}\n    for c in (25, 10, 5, 1):\n        if change >= c:\n            coins[c] = change // c\n            change %%= c\n    return coins\n".replace("%%", "%")
    desc = "Write a function `vending_change(paid, price)` that returns a dictionary mapping coin values to counts making the change `paid - price` using the fewest coins with denominations 25, 10, 5, 1. Only include coins with a positive count. If paid < price, return an empty dictionary."
    cases = [(100, 45), (50, 25), (10, 10), (30, 29), (5, 10), (99, 49), (1, 0)]
    out.append(spec("state", "Vending machine change", fn, desc, ref, cases[:2], cases[2:]))
    fn = "action_transition"
    ref = "def action_transition(state, action):\n    if state == 'idle' and action == 'start':\n        return 'running'\n    if state == 'running' and action == 'pause':\n        return 'paused'\n    if state == 'running' and action == 'stop':\n        return 'idle'\n    if state == 'paused' and action == 'resume':\n        return 'running'\n    if state == 'paused' and action == 'stop':\n        return 'idle'\n    return state\n"
    desc = "Write a function `action_transition(state, action)` for a task state machine with states 'idle', 'running', 'paused'. Valid moves: idle+start -> running; running+pause -> paused; running+stop -> idle; paused+resume -> running; paused+stop -> idle. Any invalid action returns the current state unchanged."
    cases = [("idle", "start"), ("running", "pause"), ("idle", "pause"), ("paused", "resume"), ("paused", "stop"), ("running", "stop"), ("idle", "stop"), ("paused", "start")]
    out.append(spec("state", "Task state machine", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_version(rng):
    out = []
    fn = "compare_versions"
    ref = "def compare_versions(a, b):\n    pa = [int(x) for x in a.split('.')]\n    pb = [int(x) for x in b.split('.')]\n    n = max(len(pa), len(pb))\n    pa += [0] * (n - len(pa))\n    pb += [0] * (n - len(pb))\n    for x, y in zip(pa, pb):\n        if x < y:\n            return -1\n        if x > y:\n            return 1\n    return 0\n"
    desc = "Write a function `compare_versions(a, b)` that compares two dot-separated numeric version strings and returns -1 if a < b, 0 if equal, or 1 if a > b. Missing trailing components are treated as 0 (so '1.0' equals '1.0.0')."
    cases = [("1.2.3", "1.2.4"), ("1.0", "1.0.0"), ("2.0", "1.9.9"), ("1.2", "1.10"), ("1.2.3", "1.2.3"), ("0.1", "0.0.9")]
    out.append(spec("version", "Compare version strings", fn, desc, ref, cases[:2], cases[2:]))
    fn = "bump_patch"
    ref = "def bump_patch(v):\n    parts = v.split('.')\n    parts[-1] = str(int(parts[-1]) + 1)\n    return '.'.join(parts)\n"
    desc = "Write a function `bump_patch(v)` that increments the last numeric component of a dot-separated version string by 1 and returns the new string (for example '1.2.3' becomes '1.2.4')."
    cases = [("1.2.3",), ("0.0.0",), ("1.9",), ("10.20.99",), ("2.0.0",), ("1.1.1",)]
    out.append(spec("version", "Bump patch version", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_checksum(rng):
    out = []
    fn = "luhn_valid"
    ref = "def luhn_valid(number):\n    digits = [int(c) for c in str(number) if c.isdigit()]\n    total = 0\n    for i, d in enumerate(reversed(digits)):\n        if i %% 2 == 1:\n            d *= 2\n            if d > 9:\n                d -= 9\n        total += d\n    return total %% 10 == 0 and len(digits) > 0\n".replace("%%", "%")
    desc = "Write a function `luhn_valid(number)` that checks the Luhn checksum of a string or integer of digits (ignoring non-digits) and returns True if it is valid, else False. Return False if there are no digits."
    cases = [("79927398713",), ("79927398710",), (4532015112830366,), (4532015112830367,), ("0",), ("",), ("18",), ("59",)]
    out.append(spec("checksum", "Luhn checksum validation", fn, desc, ref, cases[:2], cases[2:]))
    fn = "weighted_checksum"
    ref = "def weighted_checksum(digits):\n    total = 0\n    for i, d in enumerate(digits):\n        total += (i + 1) * d\n    return total %% 11\n".replace("%%", "%")
    desc = "Write a function `weighted_checksum(digits)` that takes a list of integers and returns the sum of (index + 1) * value for each element, modulo 11."
    cases = [([1, 2, 3],), ([0, 0, 0],), ([5],), ([9, 8, 7, 6],), ([1, 1, 1, 1],), ([10, 20],), ([3, 1, 4, 1, 5],)]
    out.append(spec("checksum", "Weighted checksum mod 11", fn, desc, ref, cases[:2], cases[2:]))
    fn = "mask_card"
    ref = "def mask_card(number):\n    digits = [c for c in str(number) if c.isdigit()]\n    if len(digits) <= 4:\n        return ''.join(digits)\n    return '*' * (len(digits) - 4) + ''.join(digits[-4:])\n"
    desc = "Write a function `mask_card(number)` that keeps only the last 4 digits of a card number (a string or integer, non-digits ignored), replaces every earlier digit with '*', and returns the masked digit string. If there are 4 or fewer digits, return the digits unchanged."
    cases = [("1234567812345678",), ("1234",), ("123456",), ("12-34-56-78",), ("9",), ("00001234",)]
    out.append(spec("checksum", "Mask card number", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_bits(rng):
    out = []
    fn = "count_set_bits"
    ref = "def count_set_bits(n):\n    return bin(n).count('1')\n"
    desc = "Write a function `count_set_bits(n)` that returns the number of 1 bits in the binary representation of non-negative integer `n`."
    cases = [(0,), (1,), (7,), (8,), (255,), (1024,), (13,), (31,)]
    out.append(spec("bits", "Count set bits", fn, desc, ref, cases[:2], cases[2:]))
    fn = "is_power_of_two"
    ref = "def is_power_of_two(n):\n    return n > 0 and (n & (n - 1)) == 0\n"
    desc = "Write a function `is_power_of_two(n)` that returns True if integer `n` is a positive power of two (1, 2, 4, 8, ...), else False."
    cases = [(1,), (2,), (3,), (8,), (0,), (-8,), (1024,), (1023,)]
    out.append(spec("bits", "Power of two check", fn, desc, ref, cases[:2], cases[2:]))
    fn = "lowest_set_bit"
    ref = "def lowest_set_bit(n):\n    return n & -n\n"
    desc = "Write a function `lowest_set_bit(n)` that returns the value of the lowest set bit of positive integer `n` (for example 12 = 1100 gives 4). Return 0 for n == 0."
    cases = [(12,), (8,), (1,), (0,), (7,), (10,), (1024,), (6,)]
    out.append(spec("bits", "Lowest set bit", fn, desc, ref, cases[:2], cases[2:]))
    fn = "toggle_bit"
    ref = "def toggle_bit(n, i):\n    return n ^ (1 << i)\n"
    desc = "Write a function `toggle_bit(n, i)` that returns the integer obtained by flipping the bit at 0-based position `i` in non-negative integer `n` (bit 0 is the least significant)."
    cases = [(0, 0), (5, 1), (5, 0), (8, 3), (255, 7), (1, 5), (0, 4), (10, 2)]
    out.append(spec("bits", "Toggle a bit", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_graphs(rng):
    out = []
    fn = "count_components"
    ref = "def count_components(n, edges):\n    parent = list(range(n))\n    def find(x):\n        while parent[x] != x:\n            parent[x] = parent[parent[x]]\n            x = parent[x]\n        return x\n    comps = n\n    for a, b in edges:\n        ra, rb = find(a), find(b)\n        if ra != rb:\n            parent[ra] = rb\n            comps -= 1\n    return comps\n"
    desc = "Write a function `count_components(n, edges)` that returns the number of connected components in an undirected graph with nodes 0..n-1 and a list of undirected edges (a, b). For n == 0 return 0."
    cases = [(5, [(0, 1), (1, 2), (3, 4)]), (3, []), (0, []), (4, [(0, 1), (2, 3), (1, 2)]), (1, []), (6, [(0, 1), (0, 1), (2, 3)])]
    out.append(spec("graphs", "Count connected components", fn, desc, ref, cases[:2], cases[2:]))
    fn = "has_path"
    ref = "def has_path(n, edges, source, target):\n    adj = {i: [] for i in range(n)}\n    for a, b in edges:\n        adj[a].append(b)\n        adj[b].append(a)\n    seen = {source}\n    stack = [source]\n    while stack:\n        x = stack.pop()\n        if x == target:\n            return True\n        for y in adj[x]:\n            if y not in seen:\n                seen.add(y)\n                stack.append(y)\n    return False\n"
    desc = "Write a function `has_path(n, edges, source, target)` that returns True if there is an undirected path between `source` and `target` in a graph with nodes 0..n-1 and edge list `edges`, else False. A node always reaches itself."
    cases = [(4, [(0, 1), (1, 2)], 0, 2), (4, [(0, 1)], 0, 3), (2, [], 0, 0), (5, [(0, 1), (2, 3), (3, 4)], 1, 4), (3, [(0, 1), (1, 2)], 2, 0), (1, [], 0, 0)]
    out.append(spec("graphs", "Undirected path existence", fn, desc, ref, cases[:2], cases[2:]))
    fn = "shortest_unweighted"
    ref = "def shortest_unweighted(n, edges, source, target):\n    adj = {i: [] for i in range(n)}\n    for a, b in edges:\n        adj[a].append(b)\n        adj[b].append(a)\n    from collections import deque\n    dist = {source: 0}\n    q = deque([source])\n    while q:\n        x = q.popleft()\n        if x == target:\n            return dist[x]\n        for y in adj[x]:\n            if y not in dist:\n                dist[y] = dist[x] + 1\n                q.append(y)\n    return -1\n"
    desc = "Write a function `shortest_unweighted(n, edges, source, target)` that returns the number of edges in a shortest undirected path between `source` and `target`, or -1 if no path exists. A node reaches itself in 0 edges."
    cases = [(4, [(0, 1), (1, 2), (0, 2)], 0, 2), (4, [(0, 1)], 0, 3), (2, [], 0, 0), (6, [(0, 1), (1, 2), (2, 3), (0, 4), (4, 3)], 0, 3), (5, [(0, 1), (1, 2)], 3, 4), (3, [(0, 1), (1, 2)], 2, 0)]
    out.append(spec("graphs", "Shortest unweighted path", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_dp(rng):
    out = []
    fn = "climb_stairs"
    ref = "def climb_stairs(n):\n    a, b = 1, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    desc = "Write a function `climb_stairs(n)` that returns the number of distinct ways to climb a staircase of `n` steps when each move climbs 1 or 2 steps. climb_stairs(0) == 1."
    cases = [(2,), (3,), (0,), (1,), (5,), (10,), (7,), (15,)]
    out.append(spec("dp", "Climb stairs", fn, desc, ref, cases[:2], cases[2:]))
    fn = "min_coins"
    ref = "def min_coins(coins, amount):\n    dp = [0] + [float('inf')] * amount\n    for x in range(1, amount + 1):\n        for c in coins:\n            if c <= x and dp[x - c] + 1 < dp[x]:\n                dp[x] = dp[x - c] + 1\n    return -1 if dp[amount] == float('inf') else int(dp[amount])\n"
    desc = "Write a function `min_coins(coins, amount)` that returns the minimum number of coins from `coins` (positive denominations, unlimited supply) needed to make `amount`, or -1 if it is impossible. Return 0 for amount 0."
    cases = [([1, 2, 5], 11), ([2], 3), ([1, 5, 10, 25], 30), ([], 0), ([3, 7], 5), ([2, 5], 8), ([1], 0)]
    out.append(spec("dp", "Minimum coins", fn, desc, ref, cases[:2], cases[2:]))
    fn = "lis_length"
    ref = "def lis_length(nums):\n    if not nums:\n        return 0\n    dp = [1] * len(nums)\n    for i in range(len(nums)):\n        for j in range(i):\n            if nums[j] < nums[i]:\n                dp[i] = max(dp[i], dp[j] + 1)\n    return max(dp)\n"
    desc = "Write a function `lis_length(nums)` that returns the length of the longest strictly increasing subsequence of `nums` (not necessarily contiguous). Return 0 for an empty list."
    cases = [([10, 9, 2, 5, 3, 7, 101, 18],), ([1, 2, 3],), ([],), ([3, 2, 1],), ([1, 1, 1],), ([5, 1, 6, 2, 7, 3],), ([2, 2, 3, 3, 4],)]
    out.append(spec("dp", "Longest increasing subsequence", fn, desc, ref, cases[:2], cases[2:]))
    fn = "max_subarray"
    ref = "def max_subarray(nums):\n    if not nums:\n        return 0\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n"
    desc = "Write a function `max_subarray(nums)` that returns the maximum sum of any non-empty contiguous subarray of `nums`; return 0 for an empty list."
    cases = [([-2, 1, -3, 4, -1, 2, 1, -5, 4],), ([1, 2, 3],), ([-5, -2, -8],), ([],), ([5],), ([-1, 0, -2],), ([2, -1, 2, -1, 2],)]
    out.append(spec("dp", "Maximum subarray sum", fn, desc, ref, cases[:2], cases[2:]))
    fn = "edit_distance"
    ref = "def edit_distance(a, b):\n    dp = list(range(len(b) + 1))\n    for i in range(1, len(a) + 1):\n        prev = dp[0]\n        dp[0] = i\n        for j in range(1, len(b) + 1):\n            cur = dp[j]\n            cost = 0 if a[i - 1] == b[j - 1] else 1\n            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)\n            prev = cur\n    return dp[-1]\n"
    desc = "Write a function `edit_distance(a, b)` that returns the minimum number of single-character insertions, deletions or replacements needed to turn string `a` into string `b`."
    cases = [("kitten", "sitting"), ("flaw", "lawn"), ("", "abc"), ("same", "same"), ("abc", ""), ("intention", "execution"), ("a", "b")]
    out.append(spec("dp", "Levenshtein edit distance", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_text_parsing(rng):
    out = []
    fn = "render_template"
    ref = "def render_template(template, values):\n    import re\n    return re.sub(r'\\{([a-zA-Z_][a-zA-Z0-9_]*)\\}', lambda m: str(values.get(m.group(1), m.group(0))), template)\n"
    desc = "Write a function `render_template(template, values)` that replaces every placeholder of the form '{name}' in `template` with str(values[name]) when `name` is a key in `values`; unknown placeholders are left unchanged. Do not use str.format (braces may be malformed)."
    cases = [("Hello, {name}!", {"name": "Ada"}), ("{a}+{b}={c}", {"a": 1, "b": 2, "c": 3}), ("no placeholders", {}), ("{x} {y}", {"x": 10}), ("{unknown}", {"z": 1}), ("{{a}}", {"a": 5}), ("{k}", {"k": None})]
    out.append(spec("text_parsing", "Render {placeholder} template", fn, desc, ref, cases[:2], cases[2:]))
    fn = "parse_duration"
    ref = "def parse_duration(text):\n    import re\n    total = 0\n    for value, unit in re.findall(r'(\d+)([hms])', text):\n        total += int(value) * {'h': 3600, 'm': 60, 's': 1}[unit]\n    return total\n"
    desc = "Write a function `parse_duration(text)` that parses a duration string made of number+unit tokens such as '1h30m' or '45s' into total seconds. Units are h (3600 s), m (60 s), s (1 s); tokens may appear in any order and adjacent."
    cases = [("1h30m",), ("45s",), ("2h",), ("",), ("1m30s",), ("10h5m3s",), ("0s",)]
    out.append(spec("text_parsing", "Parse duration to seconds", fn, desc, ref, cases[:2], cases[2:]))
    fn = "wrap_text"
    ref = "def wrap_text(text, width):\n    lines = []\n    cur = ''\n    for word in text.split():\n        if not cur:\n            cur = word\n        elif len(cur) + 1 + len(word) <= width:\n            cur += ' ' + word\n        else:\n            lines.append(cur)\n            cur = word\n    if cur:\n        lines.append(cur)\n    return lines\n"
    desc = "Write a function `wrap_text(text, width)` that greedily wraps `text` into lines of at most `width` characters, breaking only at whitespace and joining words with single spaces. Words longer than `width` are placed on their own line. Return a list of lines; return [] for empty or whitespace-only text."
    cases = [("the quick brown fox jumps", 10), ("a b c d", 3), ("", 5), ("hello world", 5), ("supercalifragilistic is long", 8), ("one two three", 7), ("   spaced   out   ", 6)]
    out.append(spec("text_parsing", "Word wrap", fn, desc, ref, cases[:2], cases[2:]))
    fn = "count_substring_overlap"
    ref = "def count_substring_overlap(text, sub):\n    if not sub:\n        return 0\n    count = 0\n    start = 0\n    while True:\n        idx = text.find(sub, start)\n        if idx == -1:\n            break\n        count += 1\n        start = idx + 1\n    return count\n"
    desc = "Write a function `count_substring_overlap(text, sub)` that counts how many times `sub` occurs in `text`, allowing overlapping matches (for example 'aaa' contains 'aa' twice). Return 0 for an empty `sub`."
    cases = [("aaaa", "aa"), ("abcabc", "abc"), ("hello", ""), ("hello", "z"), ("abababa", "aba"), ("mississippi", "issi"), ("aaa", "a")]
    out.append(spec("text_parsing", "Count overlapping substrings", fn, desc, ref, cases[:2], cases[2:]))
    fn = "url_query"
    ref = "def url_query(url):\n    if '?' not in url:\n        return {}\n    query = url.split('?', 1)[1]\n    out = {}\n    for part in query.split('&'):\n        if '=' in part:\n            k, v = part.split('=', 1)\n            out[k] = v\n    return out\n"
    desc = "Write a function `url_query(url)` that extracts the query string of a URL after the first '?' and returns a dictionary of key=value pairs separated by '&'. Split each pair at the first '=' only; skip segments without '='; do not URL-decode. Return {} when there is no query string."
    cases = [("https://x.test/p?a=1&b=2",), ("https://x.test/p",), ("https://x.test/p?flag&k=v=w",), ("?a=",), ("https://x.test/p?x=1&x=2",), ("https://x.test/p?&&a=b",)]
    out.append(spec("text_parsing", "Parse URL query string", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_validation(rng):
    out = []
    fn = "is_valid_ipv4"
    ref = "def is_valid_ipv4(s):\n    parts = s.split('.')\n    if len(parts) != 4:\n        return False\n    for p in parts:\n        if not p.isdigit() or (len(p) > 1 and p[0] == '0'):\n            return False\n        if int(p) > 255:\n            return False\n    return True\n"
    desc = "Write a function `is_valid_ipv4(s)` that returns True if `s` is a valid IPv4 address: exactly four dot-separated decimal octets 0-255 with no leading zeros (except '0' itself) and no signs or spaces."
    cases = [("192.168.0.1",), ("255.255.255.255",), ("256.1.1.1",), ("1.2.3",), ("01.2.3.4",), ("0.0.0.0",), ("1.2.3.4.5",), ("a.b.c.d",)]
    out.append(spec("validation", "Validate IPv4 address", fn, desc, ref, cases[:2], cases[2:]))
    fn = "is_valid_username"
    ref = "def is_valid_username(s, min_len=3):\n    if len(s) < min_len or len(s) > 20:\n        return False\n    if not (s[0].isalpha()):\n        return False\n    return all(c.isalnum() or c == '_' for c in s)\n"
    desc = "Write a function `is_valid_username(s, min_len=3)` that returns True if `s` has length between `min_len` and 20 inclusive, starts with a letter, and contains only ASCII letters, digits and underscores."
    cases = [("ada_lovelace",), ("bob",), ("ab",), ("1abc",), ("a" * 21,), ("Ada-1",), ("x",), ("user_123",)]
    out.append(spec("validation", "Validate username", fn, desc, ref, cases[:2], cases[2:]))
    fn = "password_rule_count"
    ref = "def password_rule_count(s):\n    rules = [len(s) >= 8, any(c.islower() for c in s), any(c.isupper() for c in s), any(c.isdigit() for c in s), any(not c.isalnum() for c in s)]\n    return sum(rules)\n"
    desc = "Write a function `password_rule_count(s)` that returns how many of these five rules `s` satisfies: length at least 8; contains a lowercase letter; contains an uppercase letter; contains a digit; contains a non-alphanumeric character."
    cases = [("Abcdef1!",), ("abc",), ("",), ("abcdefgh",), ("ABCDEFG1",), ("aA1!aA1!",), ("12345678",)]
    out.append(spec("validation", "Count password rules", fn, desc, ref, cases[:2], cases[2:]))
    fn = "normalize_spaces"
    ref = "def normalize_spaces(s):\n    return ' '.join(s.split())\n"
    desc = "Write a function `normalize_spaces(s)` that strips leading and trailing whitespace from `s` and replaces every run of whitespace with a single space."
    cases = [("  hello   world  ",), ("a\tb\nc",), ("",), ("   ",), ("single",), ("  leading",)]
    out.append(spec("validation", "Normalize whitespace", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_vectors(rng):
    out = []
    fn = "dot_product"
    ref = "def dot_product(a, b):\n    return sum(x * y for x, y in zip(a, b))\n"
    desc = "Write a function `dot_product(a, b)` that returns the dot product of two numeric lists of equal length, or 0 for empty lists."
    cases = [([1, 2, 3], [4, 5, 6]), ([0, 0], [1, 2]), ([], []), ([2, -1], [3, 4]), ([-1, -2, -3], [1, 2, 3]), ([5], [5])]
    out.append(spec("vectors", "Dot product", fn, desc, ref, cases[:2], cases[2:]))
    fn = "poly_eval"
    ref = "def poly_eval(coeffs, x):\n    result = 0\n    for c in reversed(coeffs):\n        result = result * x + c\n    return result\n"
    desc = "Write a function `poly_eval(coeffs, x)` evaluating the polynomial whose coefficients are given in increasing order of power (coeffs[i] is the coefficient of x**i) at the integer point `x`. Return 0 for an empty coefficient list."
    cases = [([1, 2, 3], 2), ([5], 7), ([], 3), ([0, 1], 4), ([2, -3, 1], 3), ([1, 1, 1, 1], 1), ([1, 0, 1], -2)]
    out.append(spec("vectors", "Evaluate polynomial", fn, desc, ref, cases[:2], cases[2:]))
    fn = "cumulative_product"
    ref = "def cumulative_product(nums):\n    out = []\n    p = 1\n    for x in nums:\n        p *= x\n        out.append(p)\n    return out\n"
    desc = "Write a function `cumulative_product(nums)` that returns a list where element i is the product nums[0] * ... * nums[i]. Return [] for an empty list."
    cases = [([1, 2, 3, 4],), ([5],), ([],), ([2, 0, 3],), ([-1, -2, 3],), ([10, 10, 10],)]
    out.append(spec("vectors", "Cumulative product", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_schedule(rng):
    out = []
    fn = "total_busy_minutes"
    ref = "def total_busy_minutes(intervals):\n    total = 0\n    last = None\n    for start, end in sorted(intervals):\n        if last is None or start >= last:\n            total += end - start\n            last = end\n        elif end > last:\n            total += end - last\n            last = end\n    return total\n"
    desc = "Write a function `total_busy_minutes(intervals)` that returns the total number of minutes covered by a list of [start, end] meeting intervals (integers, start <= end), merging overlaps. Touching intervals [1, 3] and [3, 5] do not double count."
    cases = [([[1, 3], [2, 5], [8, 10]],), ([[0, 0]],), ([],), ([[1, 4], [4, 6]],), ([[5, 6], [1, 2]],), ([[1, 10], [2, 3], [4, 5]],)]
    out.append(spec("schedule", "Total busy minutes", fn, desc, ref, cases[:2], cases[2:]))
    fn = "earliest_finish_order"
    ref = "def earliest_finish_order(intervals):\n    return [idx for idx, (s, e) in sorted(enumerate(intervals), key=lambda x: (x[1][1], x[0]))]\n"
    desc = "Write a function `earliest_finish_order(intervals)` that takes a list of [start, end] intervals and returns the list of their original indices sorted by increasing end time, breaking ties by smaller original index."
    cases = [([[1, 3], [2, 2], [4, 5]],), ([[5, 8], [1, 9], [2, 3]],), ([],), ([[1, 2]],), ([[0, 5], [0, 5], [1, 2]],), ([[3, 4], [1, 4], [2, 4]],)]
    out.append(spec("schedule", "Sort intervals by finish time", fn, desc, ref, cases[:2], cases[2:]))
    return out
