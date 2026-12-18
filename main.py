import os
import sys
from math import gcd, isqrt

# Sieve of Eratosthenes up to 1000: trial-dividing by these 168 primes
# strips the small factors of smooth composites almost for free, and
# leaves only prime / prime-power / hard-semiprime cofactors behind.
_bs = bytearray(b"\x01") * 2001
_bs[0:2] = b"\x00\x00"
for _i in range(2, 45):
    if _bs[_i]:
        _bs[_i * _i :: _i] = b"\x00" * len(_bs[_i * _i :: _i])
_PRIMES_2000 = [i for i in range(2001) if _bs[i]]
SMALL_PRIMES = [p for p in _PRIMES_2000 if p <= 1000]
del _bs, _i

# Pollard p-1 exponents: product of prime powers p**e <= bound, split
# into two stages.  pow(2, M, n) runs in C, so stage 1 (bound 500)
# costs a fraction of a millisecond yet splits a composite whenever
# a prime factor p has p-1 500-smooth -- about a third of 24-bit
# factors and a twentieth of 31-bit ones.  Stage 2 (bound 2000) is
# only worth its extra pow on large cofactors, where rho is dearest.
def _p1_exponent(lo, hi):
    m = 1
    for p in _PRIMES_2000:
        if p > hi:
            break
        if p <= lo:
            continue
        pe = p
        while pe * p <= hi:
            pe *= p
        m *= pe
    return m


P1_STAGE1 = _p1_exponent(0, 500)
# Stage 2 tops stage 1 up to the full lcm(1..2000) exponent, including
# the extra prime powers of small primes (2**10, 3**6, ...) above 500.
P1_STAGE2 = _p1_exponent(0, 2000) // P1_STAGE1
del _PRIMES_2000, _p1_exponent


def pollard_p1(n):
    """Try to split composite n by Pollard's p-1 method; None on failure."""
    a = pow(2, P1_STAGE1, n)
    g = gcd(a - 1, n)
    if 1 < g < n:
        return g
    if g == n or n < 1 << 54:
        return None
    a = pow(a, P1_STAGE2, n)
    g = gcd(a - 1, n)
    return g if 1 < g < n else None


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2**64.

    Small ranges use the shortest proven base sets; the general case
    uses Jim Sinclair's 7 bases, valid below 2**64.  pow(a, d, n) is
    C-speed, so a 62-bit prime costs well under a tenth of a ms.
    """
    if n < 2:
        return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    for a in bases:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_brent(n):
    """Return a nontrivial factor of composite n (Brent's rho variant).

    Differences are accumulated into one product and a single gcd is
    taken per block of 256 steps, so the inner loop is just a modular
    squaring and a multiply per step.
    """
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y = 2 + c
        r = 1
        q = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = 256 if r - k > 256 else r - k
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = gcd(q, n)
                k += 256
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(abs(x - ys), n)
        if g != n:
            return g
        c += 1  # unlucky polynomial: retry with the next constant


def factorize(n, out, stripped=False):
    """Add the prime factorisation of n into dict out (prime -> exponent).

    ``stripped`` means n is already known to have no prime factor
    <= 1000 (true for every recursive call below), so trial division
    is skipped there instead of being repeated on each rho factor.
    """
    if n == 1:
        return
    if not stripped:
        for p in SMALL_PRIMES:
            if p * p > n:
                break
            if n % p == 0:
                e = 0
                while n % p == 0:
                    n //= p
                    e += 1
                out[p] = out.get(p, 0) + e
                if n == 1:
                    return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    r = isqrt(n)
    if r * r == n:
        sub = {}
        factorize(r, sub, True)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    d = pollard_p1(n) if n >= 1 << 36 else None
    if d is None:
        d = pollard_brent(n)
    factorize(d, out, True)
    factorize(n // d, out, True)


def sigma(n, cache):
    """Sum of all positive divisors of n, memoised across the test."""
    got = cache.get(n)
    if got is not None:
        return got
    fac = {}
    factorize(n, fac)
    total = 1
    for p, e in fac.items():
        total *= (p ** (e + 1) - 1) // (p - 1)
    cache[n] = total
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    count = nums[0]
    values = nums[1 : 1 + count] if len(nums) > count else nums[1:]
    cache = {}
    return "\n".join(str(sigma(v, cache)) for v in values) + "\n"


def main():
    if os.path.isdir("/input"):
        names = sorted(os.listdir("/input"))
        if names:
            name = names[0]
            with open("/input/" + name, "rb") as fh:
                data = fh.read()
            os.makedirs("/output", exist_ok=True)
            out_name = name.rsplit(".", 1)[0] + ".out"
            with open("/output/" + out_name, "w") as fh:
                fh.write(solve(data))
            return
    sys.stdout.write(solve(sys.stdin.buffer.read()))


main()
