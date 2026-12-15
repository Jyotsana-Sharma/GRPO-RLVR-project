## SFT only (reasoning warm start): 4 wrong of 300

**validation_0014** `(99 - 42) * 8` = 456 (hard), model said 464

```
99 - 42 = 57
57 * 8 = 464
FINAL: 464
```

**validation_0095** `57 * 79 - 22` = 4481 (hard), model said 4581

```
57 * 7 = 409
409 * 10 = 4090
57 * 9 = 513
4090 + 513 = 4603
4603 - 22 = 4581
FINAL: 4581
```

**validation_0108** `78 * 97 - 68` = 7498 (hard), model said 7598

```
78 * 9 = 702
702 * 10 = 7020
78 * 7 = 546
7020 + 546 = 7566
7566 - 68 = 7598
FINAL: 7598
```

**validation_0191** `56 * 9` = 504 (medium), model said 464

```
56 * 9 = 464
FINAL: 464
```

## Final: SFT + GRPO (V11): 4 wrong of 300

**validation_0095** `57 * 79 - 22` = 4481 (hard), model said 4581

```
57 * 7 = 409
409 * 10 = 4090
57 * 9 = 513
4090 + 513 = 4603
4603 - 22 = 4581
FINAL: 4581
```

**validation_0107** `(53 - 34) * 8` = 152 (hard), model said 72

```
53 - 34 = 9
9 * 8 = 72
FINAL: 72
```

**validation_0108** `78 * 97 - 68` = 7498 (hard), model said 7508

```
78 * 9 = 702
702 * 10 = 7020
78 * 7 = 546
7020 + 546 = 7566
7566 - 68 = 7508
FINAL: 7508
```

**validation_0211** `48 * 64 - 67` = 3005 (hard), model said 2905

```
48 * 6 = 288
288 * 10 = 2880
48 * 4 = 192
2880 + 192 = 3072
3072 - 67 = 2905
FINAL: 2905
```

