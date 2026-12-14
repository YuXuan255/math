#!/usr/bin/env python3
"""Exact local certificate for the rational joint spectral radius manuscript.
Only Python 3's standard library. No matrix of the final dimension is formed.
The finite checks are coefficient identities, NOT a test of finitely many
matrix products. Run as: python3 verify_jsr.py
"""
from fractions import Fraction as Q
from itertools import product

N = 8
one = [Q(1)] + [Q(0)]*N
z = [Q(0), Q(1)] + [Q(0)]*(N-1)
kappas = [Q(1, 2), Q(1), Q(3, 2)]
weights = [4, -5, 2]
A = 105

def check(cond, context):
    if not cond:
        raise ArithmeticError(context)

def add(*series):
    return [sum(col) for col in zip(*series)]

def mul(a, b):
    return [sum(a[j]*b[i-j] for j in range(i+1)) for i in range(N+1)]

def scale(a, c):
    return [c*x for x in a]

def inv(a):
    out = [1/a[0]]
    for i in range(1, N+1):
        out.append(-sum(a[j]*out[i-j] for j in range(1, i+1))/a[0])
    return out

def log1(a):
    check(a[0] == 1, "log must have constant term 1")
    out = [Q(0)]
    # a * (log a)' = a'
    for i in range(1, N+1):
        out.append(a[i] - sum(Q(j, i)*out[j]*a[i-j] for j in range(1, i)))
    return out

def local_coeffs(k):
    b = 1-k
    z2 = mul(z, z)
    x = add(one, scale(z2, b*(1-2*k)))
    P = one
    for _ in range(5):
        P = add(x, scale(mul(z2, inv(P)), -b*b))
    check(mul(P, P) == add(mul(x, P), scale(z2, -b*b)), ("P", k))
    t = mul(z, inv(P))
    lp = scale(log1(P), Q(1, 2))
    state, coeff = {(): one}, {}
    for n in range(1, N+1):
        for v in product((1, -1), repeat=n):
            u = scale(mul(t, state[v[1:]]), v[0])
            den = add(one, scale(u, -k))
            state[v] = add(one, mul(u, inv(den)))
            coeff[v] = add(lp, log1(den))[n]
    return coeff

def moment_check():
    total = 0
    for w in weights:
        terms = [(1, A*w), (3, -2*A*w//3), (5, -A*w//5), (7, -A*w//7)]
        count = sum(m*(v if v >= 0 else -10*v) for m, v in terms)
        total += count
        for j in range(1, 9):
            # At negative multiplicity replace each root by its products
            # with all nontrivial 11th roots. Sum of their j-th powers is -1.
            val = sum((m if j % m == 0 else 0) *
                      (v if v >= 0 else (-v)*(-1 if j % 11 else 10))
                      for m, v in terms)
            desired = (1 if j in (1, 2, 4, 8) else
                      (-1 if j in (3, 6) else 0))
            check(val == desired*A*w, (w, j, val))
        print("weight", w, "positive multiplicity", count)
    check(total == 33180, total)
    print("Root filter OK; total factors:", total)

def parse(src):
    return {p.split(':')[0]: Q(int(p.split(':')[1]), 8) for p in src.split()}

pot4 = parse("00:0 01:0 10:8 11:8")
pot6 = parse("0000:8 0001:8 0010:0 0100:0 0101:0 1000:34 1001:34 1010:42")
pot8 = parse("""000000:8 000001:8 000010:0 000100:0 000101:0
001000:30 001010:22 010000:22 010001:22 010100:30 010101:30
100000:169 100001:169 100010:161 101000:291 101010:299""")

def delta(potential, d):
    return potential.get(d[1:], 0) - potential.get(d[:-1], 0)

def pair(d, step):
    return any(d[i] == d[i+step] == '1' for i in range(len(d)-step))

def main():
    moment_check()
    tables = [local_coeffs(k) for k in kappas]
    def W(x):
        return sum(w*t[x] for w, t in zip(weights, tables))
    for n in (1, 2, 3):
        for x in product((1, -1), repeat=n):
            rhs = 0 if n < 3 else Q(x[0]-x[1], 2)
            check(W(x) == rhs, ("low degree", x, W(x), rhs))
    print("Degrees 1, 2, 3 OK, including telescoping.")
    for n, pot in [(4, pot4), (6, pot6), (8, pot8)]:
        valid = count = 0
        maximum = Q(0)
        for digits in product("01", repeat=n-1):
            d = ''.join(digits)
            x = [1]
            for bit in digits:
                x.append(x[-1] * (1 if bit == '1' else -1))
            w = W(tuple(x))
            check(w == W(tuple(-a for a in x)), ("global flip", n, d))
            maximum = max(maximum, abs(w))
            count += 1
            if n >= 6 and pair(d, 1): continue
            if n == 8 and pair(d, 3): continue
            valid += 1
            cap = delta(pot, d)
            if n == 4:
                check(w == cap - 4*(d[:2]=='11'), (n, d, w, cap))
            elif n == 6:
                check(w == cap + 4*(d[0]==d[3]=='1'), (n, d, w, cap))
            else:
                b = int(d[0]==d[5]=='1') + int(d[:6] in ('000000', '101010'))
                check(w <= cap-b, (n, d, w, cap, b))
        print("degree", n, "allowed/all windows:", valid, "/", count,
              "max |W| on all windows:", maximum)
    print("All finite coefficient certificates passed exactly.")

if __name__ == '__main__':
    main()

