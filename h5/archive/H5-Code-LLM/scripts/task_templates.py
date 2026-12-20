"""Synthetic Python task families (original, generated from scratch; no benchmark problems)."""
import random
import re


def spec(family, title, fn_name, desc, ref_code, public_args, private_args, tags=None):
    return {"family": family, "title": title, "fn_name": fn_name, "description": desc.strip(),
            "ref_code": ref_code.strip() + "\n", "public_args": public_args, "private_args": private_args,
            "tags": tags or []}


def arg_expr(args):
    return ", ".join(repr(a) for a in args)


def compile_ref(sp):
    ns = {}
    exec(sp["ref_code"], ns)
    return ns[sp["fn_name"]]


def make_tests(sp):
    fn = compile_ref(sp)
    pub = [f"assert {sp['fn_name']}({arg_expr(a)}) == {repr(fn(*a))}" for a in sp["public_args"]]
    priv = [f"assert {sp['fn_name']}({arg_expr(a)}) == {repr(fn(*a))}" for a in sp["private_args"]]
    return pub, priv


def finalize(sp):
    pub, priv = make_tests(sp)
    sp["public_tests"] = pub
    sp["private_tests"] = priv
    sp["tests"] = pub + priv
    sp["prompt"] = sp["description"].rstrip() + "\n\nExamples:\n" + "\n".join(pub)
    return sp


def rand_ints(rng, n, lo=-20, hi=20):
    return [rng.randint(lo, hi) for _ in range(n)]


def seq_cases(rng, make, n_pub, n_priv, lo=-15, hi=15, min_len=3, max_len=8):
    """Generic helper for list-input families: make(rng, length) -> args tuple."""
    out = []
    for _ in range(n_pub + n_priv):
        out.append(make(rng, rng.randint(min_len, max_len)))
    return out[:n_pub], out[n_pub:]


# ---------------------------------------------------------------- string basics
def fam_string_ops(rng):
    out = []
    words_pool = ["alpha", "bravo", "cobalt", "delta", "ember", "frost", "gamma", "harbor", "ivory", "jolly",
                  "karma", "lunar", "mango", "noble", "olive", "pixel", "quartz", "river", "solar", "tiger"]
    # count vowels with configurable vowel set
    for vowels, label in [("aeiou", "standard vowels"), ("aeiouy", "vowels plus y"), ("aeo", "a, e and o only")]:
        fn = "count_vowels_" + ("std" if vowels == "aeiou" else ("y" if "y" in vowels else "aeo"))
        ref = ("def %s(s):\n    return sum(1 for ch in s.lower() if ch in %r)\n" % (fn, vowels))
        p, q = seq_cases(rng, lambda r, n: (r.choice(["hello world", "AEIOU", "rhythm", "banana split", "xylophone", "queue", "sky", "education"]) + str(r.randint(0, 9)),), 2, 6)
        out.append(spec("string_ops", "Count %s" % label, fn, "Write a function `%s(s)` that returns the number of letters in `s` that belong to the vowel set {%s}, case-insensitively. Non-letter characters and characters outside the set are not counted. Return 0 for an empty string." % (fn, ", ".join(vowels)), ref, p, q))
    # word count / reverse words / initials / mask digits / truncate / remove char
    modes = [
        ("count_words", "count space-separated words", "Write a function `count_words(text)` that returns the number of whitespace-separated words in `text` (using `split()`). Return 0 for an empty or whitespace-only string.",
         "def count_words(text):\n    return len(text.split())\n", lambda r, n: (" ".join(r.choice(words_pool) for _ in range(n)),)),
        ("reverse_words", "reverse word order", "Write a function `reverse_words(text)` that returns the words of `text` in reverse order, joined by single spaces. Leading, trailing and repeated whitespace must be normalized to single spaces.",
         "def reverse_words(text):\n    return ' '.join(reversed(text.split()))\n", lambda r, n: ("  ".join(r.choice(words_pool) for _ in range(n)) + " ",)),
        ("initials", "initials from a full name", "Write a function `initials(full_name)` that takes a name with words separated by spaces and returns the uppercase first letter of each word concatenated (for example 'ada lovelace' becomes 'AL'). Ignore extra whitespace.",
         "def initials(full_name):\n    return ''.join(w[0].upper() for w in full_name.split())\n", lambda r, n: (" ".join(r.choice(words_pool).capitalize() for _ in range(n)),)),
        ("mask_digits", "mask all digits", "Write a function `mask_digits(s)` that replaces every decimal digit character in `s` with the character '#' and leaves all other characters unchanged.",
         "def mask_digits(s):\n    return ''.join('#' if ch.isdigit() else ch for ch in s)\n", lambda r, n: ("".join(r.choice("abcXYZ -0123456789") for _ in range(5 + 3 * n)),)),
        ("remove_char", "remove all occurrences of a character", "Write a function `remove_char(s, ch)` that returns `s` with every occurrence of the single character `ch` removed. Other characters keep their order.",
         "def remove_char(s, ch):\n    return s.replace(ch, '')\n", lambda r, n: ("".join(r.choice("abracadabra!") for _ in range(6 + 2 * n)), r.choice("abc!r"))),
        ("first_unique_char", "index of first non-repeating character", "Write a function `first_unique_char(s)` that returns the index (0-based) of the first character in `s` that occurs exactly once, or -1 if every character repeats or `s` is empty.",
         "def first_unique_char(s):\n    for i, ch in enumerate(s):\n        if s.count(ch) == 1:\n            return i\n    return -1\n", lambda r, n: ("".join(r.choice("aabbcdef") for _ in range(n + 4)),)),
        ("char_frequency", "frequency map of letters", "Write a function `char_frequency(s)` that returns a dictionary mapping each lowercase letter appearing in `s` (case-insensitive) to its count. Non-letter characters are ignored.",
         "def char_frequency(s):\n    d = {}\n    for ch in s.lower():\n        if ch.isalpha():\n            d[ch] = d.get(ch, 0) + 1\n    return d\n", lambda r, n: ("".join(r.choice("AaBbCc! -xy") for _ in range(6 + 2 * n)),)),
        ("truncate_text", "truncate with suffix", "Write a function `truncate_text(text, limit)` that returns `text` unchanged if its length is at most `limit`; otherwise returns the first `limit` characters followed by '...' (so the result is longer than `limit`).",
         "def truncate_text(text, limit):\n    return text if len(text) <= limit else text[:limit] + '...'\n", lambda r, n: ("".join(r.choice("abcdefghij ") for _ in range(n + 5)), r.randint(2, n + 3))),
    ]
    for fn, label, desc, ref, mk in modes:
        p, q = seq_cases(rng, mk, 2, 7, min_len=3, max_len=7)
        out.append(spec("string_ops", label.capitalize(), fn, desc, ref, p, q))
    # is_anagram pair
    for fn, desc, ref in [
        ("is_anagram", "Write a function `is_anagram(a, b)` that returns True when `a` and `b` are anagrams ignoring case and spaces, else False.",
         "def is_anagram(a, b):\n    return sorted(a.replace(' ', '').lower()) == sorted(b.replace(' ', '').lower())\n"),
        ("is_palindrome_clean", "Write a function `is_palindrome_clean(s)` that returns True when `s` reads the same forwards and backwards after removing non-alphanumeric characters and ignoring case.",
         "def is_palindrome_clean(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]\n"),
    ]:
        if fn == "is_anagram":
            pairs = [("listen", "silent"), ("Dormitory", "dirty room"), ("hello", "world"), ("a gentleman", "elegant man"), ("abc", "cba"), ("ab", "abb"), ("", ""), ("The eyes", "they see")]
            p, q = pairs[:2], pairs[2:]
            refc = ref
        else:
            pairs = [("A man, a plan, a canal: Panama",), ("race a car",), ("",), ("0P",), ("ab_a",), ("Was it a car or a cat I saw?",), ("hello",), ("12321",), ("No lemon, no melon",), ("abc ba",)]
            p, q = pairs[:2], pairs[2:]
            refc = ref
        out.append(spec("string_ops", fn.replace("_", " ").capitalize(), fn, desc, refc, p, q))
    return out


# ---------------------------------------------------------------- ciphers / encodings
def fam_caesar(rng):
    out = []
    for shift in (3, 5, 7, 11, 13, 20):
        for mode in ("encode", "decode"):
            fn = "caesar_%s_%d" % (mode, shift)
            s = shift if mode == "encode" else -shift
            ref = ("def %s(text):\n    out = []\n    for ch in text:\n        if ch.isalpha():\n            base = ord('A') if ch.isupper() else ord('a')\n            out.append(chr((ord(ch) - base + %d) %% 26 + base))\n        else:\n            out.append(ch)\n    return ''.join(out)\n" % (fn, s))
            if mode == "encode":
                desc = "Write a function `%s(text)` that applies a Caesar cipher encoding with shift %d: each ASCII letter is shifted forward by %d positions in the alphabet (wrapping around from z to a). Uppercase and lowercase letters keep their case; non-letter characters are unchanged." % (fn, shift, shift)
            else:
                desc = "Write a function `%s(text)` that applies a Caesar cipher decoding with shift %d: each ASCII letter is shifted backward by %d positions in the alphabet (wrapping around from a to z). Uppercase and lowercase letters keep their case; non-letter characters are unchanged." % (fn, shift, shift)
            vals = ["Hello, World!", "abc XYZ", "Attack at dawn!", "zzz", "", "Python 3.12", "The quick brown fox"]
            p, q = [(v,) for v in vals[:2]], [(v,) for v in vals[2:]]
            out.append(spec("caesar", "Caesar %s shift %d" % (mode, shift), fn, desc, ref, p, q))
    return out


def fam_rle(rng):
    out = []
    samples = ["aaabbc", "a", "", "abcd", "wwwwwwwwwwww", "zzzaaaz", "mississippi", "aaabbbcccd", "x", "aabbaabb"]
    enc = "def rle_encode(s):\n    out = []\n    i = 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n        out.append(s[i] + str(j - i))\n        i = j\n    return ''.join(out)\n"
    out.append(spec("rle", "Run-length encode", "rle_encode", "Write a function `rle_encode(s)` that run-length encodes `s` into a string where each maximal run of the same character becomes that character followed by its count in decimal, for example 'aaabbc' becomes 'a3b2c1'. Return an empty string for empty input.", enc, [(x,) for x in samples[:2]], [(x,) for x in samples[2:]]))
    dec = "def rle_decode(s):\n    out = []\n    i = 0\n    while i < len(s):\n        ch = s[i]\n        j = i + 1\n        while j < len(s) and s[j].isdigit():\n            j += 1\n        out.append(ch * int(s[i + 1:j]))\n        i = j\n    return ''.join(out)\n"
    enc_samples = ["a3b2c1", "a1", "", "a12", "z3a2", "m1i1s2i1s2i1p2i1"]
    out.append(spec("rle", "Run-length decode", "rle_decode", "Write a function `rle_decode(s)` that decodes a run-length encoded string where each letter is followed by one or more digits giving its repeat count (for example 'a3b2' becomes 'aaabb'). Input is always valid and letter groups are non-empty.", dec, [(x,) for x in enc_samples[:2]], [(x,) for x in enc_samples[2:]]))
    # pairs encoding / longest run
    ref_pairs = "def rle_pairs(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return out\n"
    out.append(spec("rle", "Run-length pairs", "rle_pairs", "Write a function `rle_pairs(s)` that returns a list of [character, count] pairs describing maximal runs of equal characters in `s`, in order. Return an empty list for empty input.", ref_pairs, [(x,) for x in samples[:2]], [(x,) for x in samples[2:]]))
    ref_max = "def longest_run(s):\n    best = 0\n    cur = 0\n    prev = None\n    for ch in s:\n        if ch == prev:\n            cur += 1\n        else:\n            prev = ch\n            cur = 1\n        best = max(best, cur)\n    return best\n"
    out.append(spec("rle", "Longest run length", "longest_run", "Write a function `longest_run(s)` that returns the length of the longest contiguous run of identical characters in `s`, or 0 for an empty string.", ref_max, [(x,) for x in samples[:2]], [(x,) for x in samples[2:]]))
    return out


# ---------------------------------------------------------------- lists / sequences
def fam_list_ops(rng):
    out = []
    lists = ["[1, 2, 3, 2, 4, 1]", "[5, 5, 5]", "[]", "[7]", "[3, 1, 4, 1, 5, 9, 2, 6]", "[-1, 0, 1, 2, 3]", "[10, 20, 30, 40, 50, 60, 70]"]
    def cases():
        p = [(eval(x),) for x in lists[:2]]
        q = [(eval(x),) for x in lists[2:]]
        return p, q
    fns = [
        ("dedupe_preserve", "Deduplicate preserving first occurrence", "Write a function `dedupe_preserve(items)` that returns a new list with duplicate values removed, keeping only the first occurrence of each value in its original order.", "def dedupe_preserve(items):\n    out = []\n    for x in items:\n        if x not in out:\n            out.append(x)\n    return out\n"),
        ("dedupe_sorted", "Deduplicate and sort", "Write a function `dedupe_sorted(items)` that returns a sorted list of the distinct values in `items`.", "def dedupe_sorted(items):\n    return sorted(set(items))\n"),
        ("unique_count", "Count distinct values", "Write a function `unique_count(items)` that returns the number of distinct values in `items`.", "def unique_count(items):\n    return len(set(items))\n"),
        ("second_largest", "Second largest distinct value", "Write a function `second_largest(nums)` that returns the second largest distinct value in `nums`, or None if there are fewer than two distinct values.", "def second_largest(nums):\n    vals = sorted(set(nums))\n    return vals[-2] if len(vals) >= 2 else None\n"),
        ("running_max", "Running maximum", "Write a function `running_max(nums)` that returns a list where element i is the maximum of `nums[0..i]`. Return an empty list for empty input.", "def running_max(nums):\n    out = []\n    for x in nums:\n        out.append(x if not out else max(out[-1], x))\n    return out\n"),
        ("filter_positive", "Keep positive values", "Write a function `filter_positive(nums)` that returns a new list containing only the values in `nums` that are strictly greater than 0, preserving order.", "def filter_positive(nums):\n    return [x for x in nums if x > 0]\n"),
        ("reverse_list", "Reverse without slicing", "Write a function `reverse_list(items)` that returns the elements of `items` in reverse order using a loop (not slicing or reversed()).", "def reverse_list(items):\n    out = []\n    for x in items:\n        out.insert(0, x)\n    return out\n"),
        ("alternating_sum", "Alternating sum", "Write a function `alternating_sum(nums)` that returns nums[0] - nums[1] + nums[2] - nums[3] + ... for the given list, or 0 for an empty list.", "def alternating_sum(nums):\n    total = 0\n    for i, x in enumerate(nums):\n        total += x if i %% 2 == 0 else -x\n    return total\n"),
    ]
    for fn, title, desc, ref in fns:
        ref = ref.replace("%%", "%")
        p, q = cases()
        out.append(spec("list_ops", title, fn, desc, ref, p, q))
    return out


# ---------------------------------------------------------------- numeric / digits
def fam_numbers(rng):
    out = []
    nums = [0, 1, 7, 10, 12, 121, 1234, 9999, 100, 907, 153, 2468]
    p, q = [(x,) for x in nums[:3]], [(x,) for x in nums[3:]]
    fns = [
        ("digit_sum", "Sum of digits", "Write a function `digit_sum(n)` that returns the sum of the decimal digits of a non-negative integer `n`.", "def digit_sum(n):\n    return sum(int(c) for c in str(n))\n"),
        ("digit_product", "Product of nonzero digits", "Write a function `digit_product(n)` that returns the product of the non-zero decimal digits of a non-negative integer `n`; return 0 for `n == 0`.", "def digit_product(n):\n    p = 1\n    for c in str(n):\n        if c != '0':\n            p *= int(c)\n    return 0 if n == 0 else p\n"),
        ("reverse_int", "Reverse integer digits", "Write a function `reverse_int(n)` that returns the integer formed by reversing the decimal digits of a non-negative integer `n` (leading zeros in the result disappear, e.g. 120 becomes 21).", "def reverse_int(n):\n    return int(str(n)[::-1])\n"),
        ("is_palindrome_int", "Integer palindrome check", "Write a function `is_palindrome_int(n)` that returns True if the decimal representation of non-negative integer `n` reads the same forwards and backwards.", "def is_palindrome_int(n):\n    s = str(n)\n    return s == s[::-1]\n"),
        ("digital_root", "Digital root", "Write a function `digital_root(n)` that repeatedly sums the digits of a non-negative integer until a single digit remains and returns it (digital_root(0) == 0).", "def digital_root(n):\n    while n >= 10:\n        n = sum(int(c) for c in str(n))\n    return n\n"),
        ("count_even_digits", "Count even digits", "Write a function `count_even_digits(n)` that returns how many digits of non-negative integer `n` are even (0, 2, 4, 6, 8).", "def count_even_digits(n):\n    return sum(1 for c in str(n) if int(c) %% 2 == 0)\n"),
        ("is_harshad", "Harshad number check", "Write a function `is_harshad(n)` that returns True if positive integer `n` is divisible by the sum of its digits, else False; return False for n <= 0.", "def is_harshad(n):\n    if n <= 0:\n        return False\n    s = sum(int(c) for c in str(n))\n    return n %% s == 0\n"),
    ]
    for fn, title, desc, ref in fns:
        ref = ref.replace("%%", "%")
        out.append(spec("numbers", title, fn, desc, ref, p, q))
    # base conversion variants
    for base in (2, 8, 16):
        fn = "to_base_%d" % base
        ref = "def %s(n):\n    if n == 0:\n        return '0'\n    digits = '0123456789ABCDEF'\n    out = []\n    while n > 0:\n        out.append(digits[n %% %d])\n        n //= %d\n    return ''.join(reversed(out))\n" % (fn, base, base)
        desc = "Write a function `%s(n)` that converts a non-negative integer `n` to its base-%d string representation using uppercase digits 0-9 and A-F as needed, with no prefix and no leading zeros (except '0' for n = 0)." % (fn, base)
        vals = [0, 1, 5, 10, 42, 255, 256, 1000]
        out.append(spec("number_base", "Convert to base %d" % base, fn, desc, ref, [(x,) for x in vals[:2]], [(x,) for x in vals[2:]]))
    return out


# ---------------------------------------------------------------- dicts / grouping / parsing
def fam_dict_ops(rng):
    out = []
    inv = "def invert_dict(d):\n    return {v: k for k, v in d.items()}\n"
    d1 = [{"a": 1, "b": 2, "c": 3}, {"x": 10, "y": 20}, {}]
    out.append(spec("dict_ops", "Invert a dictionary", "invert_dict", "Write a function `invert_dict(d)` that returns a new dictionary mapping each value of `d` to its key. All values in `d` are unique and hashable.", inv, [(x,) for x in d1[:2]], [(x,) for x in d1[2:]]))
    merge = "def merge_sum(a, b):\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = out.get(k, 0) + v\n    return out\n"
    pairs = [({"a": 1, "b": 2}, {"b": 3, "c": 4}), ({"x": 0}, {"x": 5}), ({}, {"k": 9}), ({"p": 1, "q": 2}, {})]
    out.append(spec("dict_ops", "Merge dictionaries by summing", "merge_sum", "Write a function `merge_sum(a, b)` that merges two dictionaries of integer values. When a key appears in both, the result maps it to the sum of both values; other keys are kept as-is. Do not modify the inputs.", merge, pairs[:2], pairs[2:]))
    grp = "def group_by_length(words):\n    out = {}\n    for w in words:\n        out.setdefault(len(w), []).append(w)\n    return out\n"
    ws = [(["cat", "dog", "bird", "fish", "ant"],), (["a", "bb", "cc", "ddd"],), ([],), (["", "x", "yy"],), (["same", "four", "size"],)]
    out.append(spec("dict_ops", "Group words by length", "group_by_length", "Write a function `group_by_length(words)` that groups the strings in `words` into a dictionary keyed by their length; each value is the list of words of that length in their original order.", grp, ws[:2], ws[2:]))
    cnt = "def count_values(d):\n    out = {}\n    for v in d.values():\n        out[v] = out.get(v, 0) + 1\n    return out\n"
    ds = [({"a": 1, "b": 2, "c": 1},), ({"x": "p", "y": "p", "z": "q"},), ({},), ({"k": 0},)]
    out.append(spec("dict_ops", "Count dictionary values", "count_values", "Write a function `count_values(d)` that returns a dictionary mapping each distinct value in `d` to the number of keys that map to it.", cnt, ds[:2], ds[2:]))
    flat = "def drop_key(d, key):\n    return {k: v for k, v in d.items() if k != key}\n"
    fs = [({"a": 1, "b": 2, "c": 3}, "b"), ({"x": 9}, "x"), ({"a": 1, "b": 2}, "z"), ({}, "a")]
    out.append(spec("dict_ops", "Drop a key", "drop_key", "Write a function `drop_key(d, key)` that returns a new dictionary equal to `d` without the entry for `key` (if `key` is absent, return an equal copy).", flat, fs[:2], fs[2:]))
    # parse key=value
    ref = "def parse_kv(text):\n    out = {}\n    for part in text.split(';'):\n        part = part.strip()\n        if not part or '=' not in part:\n            continue\n        k, v = part.split('=', 1)\n        out[k.strip()] = v.strip()\n    return out\n"
    kv = ["a=1;b=2;c=3", " name = Ada ; lang = python ", "", "k=v=w;x=;y=5", "single=1", "a=hello; b=world"]
    out.append(spec("dict_ops", "Parse key=value pairs", "parse_kv", "Write a function `parse_kv(text)` that parses semicolon-separated `key=value` pairs into a dictionary. Strip whitespace around keys and values, skip empty segments and segments without '=', and split each segment at the first '=' only. Values stay strings.", ref, [(x,) for x in kv[:2]], [(x,) for x in kv[2:]]))
    # version tuple
    ref = "def version_tuple(s):\n    return tuple(int(p) for p in s.split('.'))\n"
    vs = ["1.2.3", "0.0.1", "10.20.30", "2.0", "1.2.3.4"]
    out.append(spec("dict_ops", "Version string to tuple", "version_tuple", "Write a function `version_tuple(s)` that converts a dot-separated version string such as '1.2.3' into a tuple of integers (1, 2, 3).", ref, [(x,) for x in vs[:2]], [(x,) for x in vs[2:]]))
    return out
