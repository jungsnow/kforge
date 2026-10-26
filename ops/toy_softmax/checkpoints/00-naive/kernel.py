import math


def softmax_rows(x):
    out = []
    for row in x:
        m = sorted(row)[-1]
        total = 0.0
        for v in row:
            total = total + math.exp(v - m)
        result = []
        for v in row:
            result.append(math.exp(v - m) / total)
        out.append(result)
    return out
