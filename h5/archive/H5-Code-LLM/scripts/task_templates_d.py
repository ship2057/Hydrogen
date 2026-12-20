"""Template families part D: extra original families to widen coverage."""
from task_templates import spec


def fam_digits_extra(rng):
    out = []
    for base in (2, 3, 5, 8):
        fn = "digit_sum_base_%d" % base
        ref = ("def %s(n):\n    total = 0\n    while n > 0:\n        total += n %% %d\n        n //= %d\n    return total\n" % (fn, base, base)).replace("%%", "%")
        desc = "Write a function `%s(n)` that returns the sum of the digits of non-negative integer `n` when written in base %d." % (fn, base)
        vals = [0, 1, 5, 10, 27, 100, 255, 1000]
        out.append(spec("digits_extra", "Digit sum in base %d" % base, fn, desc, ref, [(x,) for x in vals[:2]], [(x,) for x in vals[2:]]))
    # digit functions
    fns = [
        ("sum_square_digits", "Sum of squared digits", "Write a function `sum_square_digits(n)` that returns the sum of the squares of the decimal digits of non-negative integer `n`.", "def sum_square_digits(n):\n    return sum(int(c) ** 2 for c in str(n))\n", [0, 1, 12, 99, 123, 2024, 7, 555]),
        ("max_digit", "Largest decimal digit", "Write a function `max_digit(n)` that returns the largest decimal digit of non-negative integer `n`.", "def max_digit(n):\n    return max(int(c) for c in str(n))\n", [0, 5, 10, 99, 123, 2024, 7, 888]),
        ("min_digit", "Smallest decimal digit", "Write a function `min_digit(n)` that returns the smallest decimal digit of non-negative integer `n`.", "def min_digit(n):\n    return min(int(c) for c in str(n))\n", [0, 5, 10, 99, 123, 2024, 7, 888]),
        ("count_zeros", "Count zero digits", "Write a function `count_zeros(n)` that returns how many decimal digits of non-negative integer `n` are 0 (for n = 0 the answer is 1).", "def count_zeros(n):\n    return str(n).count('0')\n", [0, 10, 100, 1010, 5, 2020, 7, 9090]),
        ("drop_last_digit", "Remove last decimal digit", "Write a function `drop_last_digit(n)` that returns non-negative integer `n` with its last decimal digit removed (for example 123 becomes 12, 5 becomes 0).", "def drop_last_digit(n):\n    return n // 10\n", [123, 5, 0, 10, 999, 7, 1000, 42]),
        ("append_digit", "Append a decimal digit", "Write a function `append_digit(n, d)` that returns the integer formed by appending digit `d` (0 <= d <= 9) to the right of non-negative integer `n`.", "def append_digit(n, d):\n    return n * 10 + d\n", [(12, 3), (0, 7), (5, 0), (99, 9), (10, 1), (7, 7), (123, 4), (0, 0)]),
    ]
    for fn, title, desc, ref, cases in fns:
        if isinstance(cases[0], tuple):
            p, q = cases[:2], cases[2:]
        else:
            p, q = [(x,) for x in cases[:2]], [(x,) for x in cases[2:]]
        out.append(spec("digits_extra", title, fn, desc, ref, p, q))
    return out


def fam_string_extra(rng):
    out = []
    fns = [
        ("is_subsequence", "Subsequence check", "Write a function `is_subsequence(a, b)` that returns True if string `a` is a subsequence of string `b` (characters of `a` appear in `b` in order, not necessarily contiguously), else False.", "def is_subsequence(a, b):\n    it = iter(b)\n    return all(ch in it for ch in a)\n", [("abc", "a1b2c3"), ("", "xyz"), ("ac", "abc"), ("ca", "abc"), ("aaa", "aa"), ("xyz", "xyz"), ("ab", "ba"), ("b", "abc")]),
        ("count_consonants", "Count consonants", "Write a function `count_consonants(s)` that returns the number of ASCII letters in `s` that are not vowels (a, e, i, o, u), case-insensitively.", "def count_consonants(s):\n    return sum(1 for c in s if c.isalpha() and c.lower() not in 'aeiou')\n", [("hello",), ("AEIOU",), ("",), ("rhythm",), ("abc 123",), ("XYZ",), ("banana",), ("q",)]),
        ("capitalize_words", "Capitalize each word", "Write a function `capitalize_words(text)` that returns `text` with each whitespace-separated word capitalized (first character uppercase, the remaining characters lowercase), joined by single spaces.", "def capitalize_words(text):\n    return ' '.join(w.capitalize() for w in text.split())\n", [("hello world",), ("tHE qUICK",), ("",), ("  a   b  ",), ("python",), ("already Done",), ("x y z",)]),
        ("swap_case", "Swap letter case", "Write a function `swap_case(s)` that returns `s` with uppercase letters converted to lowercase and lowercase letters converted to uppercase; non-letters are unchanged.", "def swap_case(s):\n    return s.swapcase()\n", [("Hello World",), ("abc123",), ("",), ("ABC",), ("MiXeD!",), ("aB cD",), ("---",)]),
        ("remove_spaces", "Remove all spaces", "Write a function `remove_spaces(s)` that returns `s` with all space characters (' ') removed.", "def remove_spaces(s):\n    return s.replace(' ', '')\n", [("a b c",), ("hello world",), ("",), ("   ",), ("nospace",), ("a  b",), (" x ",)]),
        ("count_upper", "Count uppercase letters", "Write a function `count_upper(s)` that returns the number of uppercase ASCII letters in `s`.", "def count_upper(s):\n    return sum(1 for c in s if c.isupper())\n", [("Hello World",), ("ABC",), ("",), ("abc",), ("A1B2C3",), ("MiXeD",), ("ZZ top",)]),
        ("first_word", "First word of a sentence", "Write a function `first_word(text)` that returns the first whitespace-separated word of `text`, or an empty string if `text` has no words.", "def first_word(text):\n    parts = text.split()\n    return parts[0] if parts else ''\n", [("hello world",), ("  leading",), ("",), ("   ",), ("one",), (" a b c ",), ("tab\tsep",)]),
        ("strip_punctuation", "Strip punctuation", "Write a function `strip_punctuation(s)` that removes all characters that are not alphanumeric or whitespace from `s`.", "def strip_punctuation(s):\n    return ''.join(c for c in s if c.isalnum() or c.isspace())\n", [("Hello, World!",), ("a-b_c",), ("",), ("!!!",), ("abc 123",), ("x.y,z",), ("(test)",)]),
    ]
    for fn, title, desc, ref, cases in fns:
        out.append(spec("string_extra", title, fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_identifiers(rng):
    out = []
    def add(fn, title, desc, ref, cases):
        out.append(spec("identifiers", title, fn, desc, ref, cases[:2], cases[2:]))
    add("snake_to_camel", "Snake case to camel case", "Write a function `snake_to_camel(name)` that converts a snake_case identifier to camelCase (for example 'hello_world' becomes 'helloWorld'). The first word stays lowercase and each later word is capitalized.", "def snake_to_camel(name):\n    parts = name.split('_')\n    return parts[0] + ''.join(p.capitalize() for p in parts[1:])\n", [("hello_world",), ("a",), ("one_two_three",), ("",), ("already",), ("x_y",), ("a_b_c_d",)])
    add("camel_to_snake", "Camel case to snake case", "Write a function `camel_to_snake(name)` that converts a camelCase or PascalCase identifier to snake_case (for example 'helloWorld' becomes 'hello_world' and 'HelloWorld' becomes 'hello_world').", "def camel_to_snake(name):\n    out = []\n    for i, ch in enumerate(name):\n        if ch.isupper() and i > 0:\n            out.append('_')\n        out.append(ch.lower())\n    return ''.join(out)\n", [("helloWorld",), ("HelloWorld",), ("simple",), ("",), ("aB",), ("setValue",), ("ABC",)])
    add("kebab_to_snake", "Kebab case to snake case", "Write a function `kebab_to_snake(name)` that replaces every hyphen in a kebab-case name with an underscore and lowercases the result.", "def kebab_to_snake(name):\n    return name.replace('-', '_').lower()\n", [("hello-world",), ("a-b-c",), ("",), ("already_snake",), ("MiXeD-Case",), ("x",), ("one-two",)])
    add("is_valid_identifier", "Valid identifier check", "Write a function `is_valid_identifier(name)` that returns True if `name` is a valid Python identifier: non-empty, first character is a letter or underscore, remaining characters are letters, digits or underscores, and it is not a Python keyword.", "import keyword\n\ndef is_valid_identifier(name):\n    return name.isidentifier() and not keyword.iskeyword(name)\n", [("my_var",), ("_x1",), ("1abc",), ("class",), ("",), ("CamelCase",), ("a-b",), ("for",)])
    return out


def fam_list_extra(rng):
    out = []
    fns = [
        ("flatten_once", "Flatten one level", "Write a function `flatten_once(items)` that flattens a list of lists by one level, preserving order.", "def flatten_once(items):\n    return [x for sub in items for x in sub]\n", [([[1, 2], [3], []],), ([[], []],), ([],), ([[1], [2, 3, 4]],), ([['a'], ['b', 'c']],), ([[5]],)]),
        ("sum_positive", "Sum positive values", "Write a function `sum_positive(nums)` that returns the sum of the elements of `nums` that are strictly greater than 0, or 0 if none.", "def sum_positive(nums):\n    return sum(x for x in nums if x > 0)\n", [([1, -2, 3],), ([-1, -2],), ([],), ([0, 0],), ([5, 5],), ([-5, 10, -1, 2],)]),
        ("move_zeros", "Move zeros to the end", "Write a function `move_zeros(nums)` that returns a new list with all zeros moved to the end while the relative order of non-zero elements is preserved.", "def move_zeros(nums):\n    nz = [x for x in nums if x != 0]\n    return nz + [0] * (len(nums) - len(nz))\n", [([0, 1, 0, 3, 12],), ([0, 0],), ([],), ([1, 2, 3],), ([0, 1, 0],), ([5, 0, 0, 2],)]),
        ("common_elements", "Common elements", "Write a function `common_elements(a, b)` that returns the sorted list of distinct values that appear in both lists `a` and `b`.", "def common_elements(a, b):\n    return sorted(set(a) & set(b))\n", [([1, 2, 3], [2, 3, 4]), ([5, 5], [5]), ([], [1]), ([3, 1, 2], [4, 2, 3]), (['a', 'b'], ['b', 'c']), ([1], [2])]),
        ("difference_sets", "Difference of lists", "Write a function `difference_sets(a, b)` that returns the sorted list of distinct values that appear in `a` but not in `b`.", "def difference_sets(a, b):\n    return sorted(set(a) - set(b))\n", [([1, 2, 3], [2]), ([5, 4], []), ([], [1]), ([3, 3, 1], [1]), (['a', 'b'], ['b']), ([1], [1])]),
        ("index_of_max", "Index of maximum", "Write a function `index_of_max(nums)` that returns the index of the first occurrence of the maximum value in a non-empty list `nums`.", "def index_of_max(nums):\n    best = 0\n    for i, x in enumerate(nums):\n        if x > nums[best]:\n            best = i\n    return best\n", [([1, 3, 3, 2],), ([5],), ([-1, -5],), ([2, 2, 2],), ([-3, 0, -1],), ([10, 1, 20, 20],)]),
        ("interleave_lists", "Interleave two lists", "Write a function `interleave_lists(a, b)` that returns a list alternating elements from `a` and `b`, starting with `a[0]`; when one list runs out, append the remaining elements of the other.", "def interleave_lists(a, b):\n    out = []\n    for i in range(max(len(a), len(b))):\n        if i < len(a):\n            out.append(a[i])\n        if i < len(b):\n            out.append(b[i])\n    return out\n", [([1, 2], ['a', 'b']), ([1], ['a', 'b', 'c']), ([], []), ([1, 2, 3], []), ([], [9]), ([1, 2, 3], [4, 5])]),
        ("count_inversions", "Count inversions", "Write a function `count_inversions(nums)` that returns the number of index pairs i < j with nums[i] > nums[j].", "def count_inversions(nums):\n    count = 0\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if nums[i] > nums[j]:\n                count += 1\n    return count\n", [([2, 1, 3],), ([3, 2, 1],), ([],), ([1, 2, 3],), ([2, 2, 1],), ([5, 1, 4, 2],)]),
    ]
    for fn, title, desc, ref, cases in fns:
        out.append(spec("list_extra", title, fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_math_extra(rng):
    out = []
    fns = [
        ("collatz_steps", "Collatz steps", "Write a function `collatz_steps(n)` that returns how many steps it takes to reach 1 from positive integer `n` using the Collatz rule: even -> n // 2, odd -> 3 * n + 1.", "def collatz_steps(n):\n    steps = 0\n    while n != 1:\n        n = n // 2 if n %% 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps\n".replace("%%", "%"), [(1,), (2,), (6,), (7,), (27,), (10,), (16,), (3,)]),
        ("factorial", "Factorial", "Write a function `factorial(n)` that returns n! for 0 <= n <= 12 (with factorial(0) == 1).", "def factorial(n):\n    out = 1\n    for i in range(2, n + 1):\n        out *= i\n    return out\n", [(0,), (1,), (3,), (5,), (10,), (12,), (2,), (7,)]),
        ("is_perfect_square", "Perfect square check", "Write a function `is_perfect_square(n)` that returns True if non-negative integer `n` is a perfect square, else False.", "def is_perfect_square(n):\n    r = int(n ** 0.5)\n    return r * r == n\n", [(0,), (1,), (2,), (4,), (9,), (15,), (16,), (100,)]),
        ("sum_divisors", "Sum of proper divisors", "Write a function `sum_divisors(n)` that returns the sum of all positive divisors of positive integer `n` that are strictly less than `n`.", "def sum_divisors(n):\n    total = 0\n    for d in range(1, n):\n        if n %% d == 0:\n            total += d\n    return total\n".replace("%%", "%"), [(1,), (6,), (2,), (12,), (28,), (9,), (10,), (7,)]),
        ("is_armstrong", "Armstrong number check", "Write a function `is_armstrong(n)` that returns True if non-negative integer `n` equals the sum of its digits each raised to the power of the number of digits (for example 153 = 1^3 + 5^3 + 3^3), else False.", "def is_armstrong(n):\n    s = str(n)\n    return n == sum(int(c) ** len(s) for c in s)\n", [(153,), (0,), (1,), (370,), (100,), (9474,), (12,), (407,)]),
        ("triangular", "Triangular number", "Write a function `triangular(n)` that returns the n-th triangular number n*(n+1)//2 for n >= 0.", "def triangular(n):\n    return n * (n + 1) // 2\n", [(0,), (1,), (3,), (10,), (100,), (5,), (7,), (20,)]),
        ("power_mod", "Modular exponentiation", "Write a function `power_mod(base, exp, mod)` that returns (base ** exp) % mod for non-negative exp and mod > 0 using fast modular exponentiation.", "def power_mod(base, exp, mod):\n    result = 1\n    base %%= mod\n    while exp > 0:\n        if exp %% 2 == 1:\n            result = (result * base) %% mod\n        base = (base * base) %% mod\n        exp //= 2\n    return result\n".replace("%%", "%"), [(2, 10, 1000), (3, 0, 7), (5, 3, 13), (2, 100, 1000000007), (10, 2, 1), (7, 5, 11), (0, 5, 9), (4, 4, 15)]),
        ("gcd_list", "GCD of a list", "Write a function `gcd_list(nums)` that returns the greatest common divisor of all integers in a non-empty list `nums` (using absolute values).", "def gcd_list(nums):\n    def g(a, b):\n        while b:\n            a, b = b, a %% b\n        return abs(a)\n    out = 0\n    for x in nums:\n        out = g(out, x)\n    return out\n".replace("%%", "%"), [([12, 18, 24],), ([7],), ([0, 5],), ([-4, 8],), ([6, 9],), ([100, 75, 50],)]),
    ]
    for fn, title, desc, ref, cases in fns:
        out.append(spec("math_extra", title, fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_stats(rng):
    out = []
    fns = [
        ("median_int", "Median of integers", "Write a function `median_int(nums)` that returns the median of a non-empty list of integers as a float: the middle value for odd length, or the average of the two middle values for even length.", "def median_int(nums):\n    s = sorted(nums)\n    n = len(s)\n    if n %% 2 == 1:\n        return float(s[n // 2])\n    return (s[n // 2 - 1] + s[n // 2]) / 2.0\n".replace("%%", "%"), [([1, 2, 3],), ([1, 2, 3, 4],), ([7],), ([5, 1, 4],), ([2, 2, 2, 2],), ([-1, 0, 1],), ([10, 20, 30, 40, 50],)]),
        ("range_span", "Range of values", "Write a function `range_span(nums)` that returns max(nums) - min(nums) for a non-empty list, or 0 for an empty list.", "def range_span(nums):\n    return max(nums) - min(nums) if nums else 0\n", [([1, 5, 3],), ([7],), ([],), ([-2, 8],), ([4, 4, 4],), ([10, 0, 5],)]),
        ("variance_pop", "Population variance", "Write a function `variance_pop(nums)` that returns the population variance of a non-empty list of numbers, rounded to 4 decimal places.", "def variance_pop(nums):\n    mean = sum(nums) / len(nums)\n    return round(sum((x - mean) ** 2 for x in nums) / len(nums), 4)\n", [([1, 2, 3],), ([2, 4, 4, 4, 5, 5, 7, 9],), ([5],), ([0, 0],), ([1, 1, 1],), ([10, 20],)]),
        ("mode_value", "Mode of integers", "Write a function `mode_value(nums)` that returns the most frequent value in a non-empty list of integers; ties are broken by the smaller value.", "def mode_value(nums):\n    counts = {}\n    for x in nums:\n        counts[x] = counts.get(x, 0) + 1\n    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]\n", [([1, 2, 2, 3],), ([4, 4, 2, 2],), ([7],), ([3, 1, 3, 1, 2],), ([-1, -1, 0],), ([5, 5, 5],)]),
        ("count_above_mean", "Count values above mean", "Write a function `count_above_mean(nums)` that returns how many elements of a non-empty list are strictly greater than its arithmetic mean.", "def count_above_mean(nums):\n    mean = sum(nums) / len(nums)\n    return sum(1 for x in nums if x > mean)\n", [([1, 2, 3, 4],), ([5],), ([2, 2, 2],), ([1, 10],), ([-1, -2, -3],), ([0, 0, 1],)]),
    ]
    for fn, title, desc, ref, cases in fns:
        out.append(spec("stats", title, fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_records(rng):
    out = []
    for key, label in (("score", "score"), ("age", "age")):
        fn = "top_by_%s" % key
        ref = "def %s(records, n):\n    ordered = sorted(records, key=lambda r: (-r['%s'], r['name']))\n    return [r['name'] for r in ordered[:n]]\n" % (fn, key)
        desc = "Write a function `%s(records, n)` that takes a list of dictionaries with keys 'name' and '%s' and returns the names of the top `n` records sorted by decreasing '%s', breaking ties by name alphabetically. Records with equal name do not occur." % (fn, key, key)
        cases = [([{"name": "ann", key: 90}, {"name": "bob", key: 85}, {"name": "cid", key: 95}], 2), ([{"name": "zoe", key: 10}, {"name": "amy", key: 10}], 1), ([], 3), ([{"name": "x", key: 1}], 5), ([{"name": "b", key: 5}, {"name": "a", key: 5}, {"name": "c", key: 9}], 3), ([{"name": "sol", key: 0}], 0)]
        out.append(spec("records", "Top n by %s" % label, fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_time_utils(rng):
    out = []
    fn = "seconds_to_hms"
    ref = "def seconds_to_hms(total):\n    h = total // 3600\n    m = (total %% 3600) // 60\n    s = total %% 60\n    return '%02d:%02d:%02d' % (h, m, s)\n".replace("%%", "%")
    desc = "Write a function `seconds_to_hms(total)` that converts a non-negative number of seconds into a zero-padded 'HH:MM:SS' string (hours may exceed 24)."
    cases = [(0,), (59,), (60,), (3661,), (86399,), (90061,), (3599,), (7200,)]
    out.append(spec("time_utils", "Seconds to HH:MM:SS", fn, desc, ref, cases[:2], cases[2:]))
    fn = "minutes_between"
    ref = "def minutes_between(start, end):\n    def parse(t):\n        h, m = t.split(':')\n        return int(h) * 60 + int(m)\n    return parse(end) - parse(start)\n"
    desc = "Write a function `minutes_between(start, end)` that takes two 'HH:MM' times on the same day and returns the number of minutes from `start` to `end` (end minus start, can be negative)."
    cases = [("09:00", "10:30"), ("23:50", "00:10"), ("12:00", "12:00"), ("08:15", "08:45"), ("18:00", "17:00"), ("00:00", "01:01")]
    out.append(spec("time_utils", "Minutes between times", fn, desc, ref, cases[:2], cases[2:]))
    fn = "add_minutes"
    ref = "def add_minutes(time_str, minutes):\n    h, m = map(int, time_str.split(':'))\n    total = (h * 60 + m + minutes) %% (24 * 60)\n    return '%02d:%02d' % (total // 60, total %% 60)\n".replace("%%", "%")
    desc = "Write a function `add_minutes(time_str, minutes)` that adds an integer number of minutes (may be negative) to a 'HH:MM' time and returns the result in 'HH:MM' format, wrapping around a 24-hour day."
    cases = [("10:00", 90), ("23:30", 45), ("00:10", -20), ("12:00", 0), ("08:45", 1440), ("23:59", 1)]
    out.append(spec("time_utils", "Add minutes to HH:MM", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_games(rng):
    out = []
    fn = "rps_winner"
    ref = "def rps_winner(p1, p2):\n    if p1 == p2:\n        return 'draw'\n    wins = {('rock', 'scissors'), ('scissors', 'paper'), ('paper', 'rock')}\n    return 'p1' if (p1, p2) in wins else 'p2'\n"
    desc = "Write a function `rps_winner(p1, p2)` for rock-paper-scissors where each argument is 'rock', 'paper' or 'scissors'. Return 'draw' if equal, 'p1' if p1 beats p2, otherwise 'p2'."
    cases = [("rock", "scissors"), ("paper", "rock"), ("rock", "rock"), ("scissors", "rock"), ("paper", "scissors"), ("scissors", "paper")]
    out.append(spec("games", "Rock-paper-scissors winner", fn, desc, ref, cases[:2], cases[2:]))
    fn = "tictactoe_winner"
    ref = "def tictactoe_winner(board):\n    lines = list(board) + [[board[r][c] for r in range(3)] for c in range(3)]\n    lines.append([board[i][i] for i in range(3)])\n    lines.append([board[i][2 - i] for i in range(3)])\n    for line in lines:\n        if line[0] != '.' and line[0] == line[1] == line[2]:\n            return line[0]\n    return 'draw' if all(c != '.' for row in board for c in row) else 'none'\n"
    desc = "Write a function `tictactoe_winner(board)` for a 3x3 tic-tac-toe board given as a list of three strings using 'X', 'O' and '.'. Return 'X' or 'O' if that player has three in a row (row, column or diagonal), otherwise 'draw' if the board is full, else 'none'."
    cases = [(["XXX", "OO.", "..."],), (["XO.", "XO.", "X.."],), (["XO.", "OX.", "..X"],), (["OOO", "XX.", "..."],), (["XOX", "OXO", "OXX"],), (["X.O", "O.X", "X.O"],)]
    out.append(spec("games", "Tic-tac-toe winner", fn, desc, ref, cases[:2], cases[2:]))
    fn = "blackjack_score"
    ref = "def blackjack_score(cards):\n    total = 0\n    aces = 0\n    for c in cards:\n        if c == 'A':\n            aces += 1\n            total += 11\n        elif c in ('J', 'Q', 'K'):\n            total += 10\n        else:\n            total += int(c)\n    while total > 21 and aces > 0:\n        total -= 10\n        aces -= 1\n    return total\n"
    desc = "Write a function `blackjack_score(cards)` that returns the best blackjack total for a list of card strings '2'-'10', 'J', 'Q', 'K', 'A'. Number cards are face value, J/Q/K are 10, and each Ace is 11 unless that would exceed 21, in which case it counts as 1."
    cases = [(["A", "K"],), (["A", "A", "9"],), (["10", "J", "Q"],), (["A", "A", "A", "A", "A"],), (["2", "3"],), (["A", "5", "6"],)]
    out.append(spec("games", "Blackjack hand score", fn, desc, ref, cases[:2], cases[2:]))
    fn = "dice_score"
    ref = "def dice_score(dice):\n    counts = {}\n    for d in dice:\n        counts[d] = counts.get(d, 0) + 1\n    score = 0\n    for v, c in counts.items():\n        if c >= 3:\n            score += v * 100 if v == 1 else v * 10\n            c -= 3\n        if v == 1:\n            score += c * 100\n        elif v == 5:\n            score += c * 50\n    return score\n"
    desc = "Write a function `dice_score(dice)` that scores a list of dice values (1-6): a triple of 1s is worth 1000, a triple of any other value v is worth v * 100; each remaining 1 is 100 and each remaining 5 is 50; all other dice score 0."
    cases = [([1, 1, 1, 5],), ([2, 2, 2, 3],), ([5, 5],), ([1, 2, 3, 4, 5, 6],), ([4, 4, 4, 4],), ([3, 3, 3],)]
    out.append(spec("games", "Dice scoring", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_encoding(rng):
    out = []
    fn = "binary_to_int"
    ref = "def binary_to_int(bits):\n    value = 0\n    for b in bits:\n        value = value * 2 + int(b)\n    return value\n"
    desc = "Write a function `binary_to_int(bits)` that converts a string of '0' and '1' characters (most significant bit first) to its integer value without using int(..., 2). An empty string returns 0."
    cases = [("1010",), ("0",), ("",), ("1111",), ("10000000",), ("1",), ("0011",)]
    out.append(spec("encoding", "Binary string to integer", fn, desc, ref, cases[:2], cases[2:]))
    fn = "int_to_binary"
    ref = "def int_to_binary(n):\n    if n == 0:\n        return '0'\n    out = []\n    while n > 0:\n        out.append(str(n %% 2))\n        n //= 2\n    return ''.join(reversed(out))\n".replace("%%", "%")
    desc = "Write a function `int_to_binary(n)` that converts a non-negative integer `n` to its binary representation as a string with no prefix and no leading zeros (except '0' for n = 0)."
    cases = [(0,), (1,), (2,), (5,), (10,), (255,), (256,), (1024,)]
    out.append(spec("encoding", "Integer to binary string", fn, desc, ref, cases[:2], cases[2:]))
    fn = "atbash"
    ref = "def atbash(text):\n    out = []\n    for ch in text:\n        if ch.isalpha():\n            base = ord('A') if ch.isupper() else ord('a')\n            out.append(chr(base + 25 - (ord(ch) - base)))\n        else:\n            out.append(ch)\n    return ''.join(out)\n"
    desc = "Write a function `atbash(text)` that applies the Atbash cipher to ASCII letters (a <-> z, b <-> y, ...), preserving case and leaving non-letter characters unchanged."
    cases = [("abc",), ("XYZ",), ("Hello, World!",), ("",), ("az AZ",), ("123",), ("Python",)]
    out.append(spec("encoding", "Atbash cipher", fn, desc, ref, cases[:2], cases[2:]))
    fn = "parity_bit"
    ref = "def parity_bit(bits):\n    return bits + str(sum(1 for b in bits if b == '1') %% 2)\n".replace("%%", "%")
    desc = "Write a function `parity_bit(bits)` that appends an even-parity bit to a string of '0'/'1' characters: append '1' if the number of 1s is odd, else '0'."
    cases = [("1011",), ("0000",), ("",), ("1",), ("111",), ("101010",)]
    out.append(spec("encoding", "Append even parity bit", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_rpn(rng):
    out = []
    fn = "eval_rpn"
    ref = "def eval_rpn(tokens):\n    stack = []\n    for t in tokens:\n        if t in ('+', '-', '*', '/'):\n            b = stack.pop()\n            a = stack.pop()\n            if t == '+':\n                stack.append(a + b)\n            elif t == '-':\n                stack.append(a - b)\n            elif t == '*':\n                stack.append(a * b)\n            else:\n                stack.append(int(a / b))\n        else:\n            stack.append(int(t))\n    return stack[-1]\n"
    desc = "Write a function `eval_rpn(tokens)` that evaluates an arithmetic expression in Reverse Polish Notation given as a list of strings (integers and operators '+', '-', '*', '/'). Division truncates toward zero. The expression is always valid."
    cases = [(["2", "1", "+", "3", "*"],), (["4", "13", "5", "/", "+"],), (["7", "-3", "/"],), (["5"],), (["2", "3", "-"],), (["10", "2", "*", "3", "+"],)]
    out.append(spec("rpn", "Evaluate RPN expression", fn, desc, ref, cases[:2], cases[2:]))
    fn = "next_greater_element"
    ref = "def next_greater_element(nums):\n    out = [-1] * len(nums)\n    stack = []\n    for i, x in enumerate(nums):\n        while stack and nums[stack[-1]] < x:\n            out[stack.pop()] = x\n        stack.append(i)\n    return out\n"
    desc = "Write a function `next_greater_element(nums)` that returns a list where position i holds the first element to the right of i that is strictly greater than nums[i], or -1 if none exists."
    cases = [([2, 1, 2, 4, 3],), ([1, 3, 2, 4],), ([5, 4, 3],), ([],), ([1, 1, 2],), ([3, 1, 4, 2],)]
    out.append(spec("rpn", "Next greater element", fn, desc, ref, cases[:2], cases[2:]))
    fn = "min_remove_parentheses"
    ref = "def min_remove_parentheses(s):\n    opened = 0\n    removed = 0\n    for ch in s:\n        if ch == '(':\n            opened += 1\n        elif ch == ')':\n            if opened > 0:\n                opened -= 1\n            else:\n                removed += 1\n    return removed + opened\n"
    desc = "Write a function `min_remove_parentheses(s)` that returns the minimum number of parentheses characters that must be removed from string `s` to make the parentheses balanced; other characters are ignored."
    cases = [("(()",), (")(",), ("abc",), ("(((",), ("()()",), ("a)b(c",), (")))(((",), ("",)]
    out.append(spec("rpn", "Minimum parentheses removals", fn, desc, ref, cases[:2], cases[2:]))
    return out


def fam_freeform_small(rng):
    out = []
    def add(fn, title, desc, ref, cases):
        out.append(spec("freeform_small", title, fn, desc, ref, cases[:2], cases[2:]))
    add("can_permute_palindrome", "Palindrome permutation check", "Write a function `can_permute_palindrome(s)` that returns True if the characters of `s` (case-insensitive, ignoring non-alphanumeric characters) can be rearranged into a palindrome, else False.", "def can_permute_palindrome(s):\n    counts = {}\n    for c in s.lower():\n        if c.isalnum():\n            counts[c] = counts.get(c, 0) + 1\n    return sum(1 for v in counts.values() if v %% 2 == 1) <= 1\n".replace("%%", "%"), [("aabb",), ("abc",), ("",), ("A man a plan a canal Panama",), ("aabbc",), ("ab",), ("aab",)])
    add("validate_seat", "Theatre seat code validate", "Write a function `validate_seat(code)` that validates a seat code like 'A12': one uppercase letter (row) followed by one or two digits (1-30, no leading zero). Return True if valid, else False.", "def validate_seat(code):\n    if len(code) < 2 or not code[0].isupper() or not code[0].isalpha():\n        return False\n    digits = code[1:]\n    if not digits.isdigit() or (len(digits) > 1 and digits[0] == '0'):\n        return False\n    return 1 <= int(digits) <= 30\n", [("A12",), ("B1",), ("A0",), ("a12",), ("A031",), ("Z30",), ("AB12",), ("C31",)])
    add("double_years", "Compound interest doubling time", "Write a function `double_years(rate_percent)` that returns the number of whole years for an investment to at least double at the given annual interest rate in percent (simple loop, no logs): start with 100.0 and multiply by (1 + rate/100) each year until the value reaches 200.0. Rate is a positive integer 1-100.", "def double_years(rate_percent):\n    value = 100.0\n    years = 0\n    while value < 200.0:\n        value *= 1.0 + rate_percent / 100.0\n        years += 1\n    return years\n", [(10,), (100,), (1,), (5,), (50,), (20,), (7,)])
    add("sparse_dot", "Sparse vector dot product", "Write a function `sparse_dot(a, b)` that computes the dot product of two sparse vectors given as dictionaries mapping index -> value. Missing indices are 0; ignore entries that are 0.", "def sparse_dot(a, b):\n    if len(a) > len(b):\n        a, b = b, a\n    return sum(v * b.get(k, 0) for k, v in a.items())\n", [({0: 2, 3: 4}, {3: 5, 4: 1}), ({}, {1: 2}), ({1: 1, 2: 2}, {2: 3}), ({0: 0, 1: 5}, {1: 2}), ({5: -2}, {5: -3, 1: 9})])
    add("expand_pairs", "Run-length decode pairs", "Write a function `expand_pairs(pairs)` that takes a list of [char, count] pairs and returns the expanded string where each char is repeated count times (count >= 0).", "def expand_pairs(pairs):\n    return ''.join(ch * count for ch, count in pairs)\n", [([['a', 3], ['b', 2]],), ([['x', 0]],), ([],), ([['z', 1], ['a', 2]],), ([['q', 5]],)])
    return out
