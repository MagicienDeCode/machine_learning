
def next(n):
    r = 0
    while n > 0:
        rest = n % 10
        r += rest * rest
        n //= 10
    return r
