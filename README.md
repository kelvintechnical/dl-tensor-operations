# Lab 02: Tensor Operations and Element-wise Math

**Series:** `dl-foundations-math` · **Lab 2 of the Novice → Expert path**
**Subjects covered:** addition, subtraction, multiplication, division, power, comparisons, logical ops, math functions (exp, log, sqrt, sin), in-place ops, reductions
**Career arcs covered:** ML Engineer (you will write these every day), AI Engineer (every loss is element-wise math), Kaggle (feature engineering), interview (fundamentals)
**Prerequisite:** [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes) (Lab 01)
**Time Estimate:** 35–45 minutes
**Difficulty arc:** Tasks 1–6 foundation · 7–12 practical · 13–17 advanced · 18–20 interview-realistic

---

## 🎯 Objective

Master every common element-wise tensor operation in PyTorch and NumPy. By the end of this lab you can build a custom loss function from primitives, recognize the `_` (underscore) in-place suffix on sight, and know which math function is numerically safe for deep learning.

---

## 🧠 Concept: Element-wise Means Position by Position

```
a = [1, 2, 3, 4]
b = [10, 20, 30, 40]

a + b applies position by position:
       1+10, 2+20, 3+30, 4+40
     = [11,  22,   33,   44]

Same idea for:
  -, *, /, **, >, <, ==, &, |, ~

Math functions like exp, log, sqrt, sin
also apply position by position:
  torch.exp([0, 1, 2]) -> [1.0, 2.718, 7.389]
```

> If both tensors have the same shape, every element-wise op returns the same shape. If they differ, **broadcasting** (Lab 04) kicks in.

---

## 📚 Operation Reference Table

| Operator | Method | Meaning |
|---|---|---|
| `+` | `torch.add(a, b)` | Element-wise add |
| `-` | `torch.sub(a, b)` | Element-wise subtract |
| `*` | `torch.mul(a, b)` | Element-wise multiply |
| `/` | `torch.div(a, b)` | Element-wise divide |
| `**` | `torch.pow(a, n)` | Element-wise power |
| `%` | `torch.remainder(a, b)` | Element-wise modulo |
| `==`, `!=` | `torch.eq`, `torch.ne` | Element-wise comparison |
| `>`, `<`, `>=`, `<=` | `torch.gt`, `torch.lt`, ... | Comparison |
| `&`, `\|`, `~` | `torch.logical_and`, ... | Boolean logic |
| `torch.exp(x)` | — | `e^x` element-wise |
| `torch.log(x)` | — | Natural log element-wise |
| `torch.sqrt(x)` | — | Square root element-wise |
| `torch.abs(x)` | — | Absolute value |
| `torch.clamp(x, min, max)` | — | Clip values into a range |
| `x.add_(1)` | — | **In-place** add (underscore suffix) |

> **The underscore rule:** any method ending in `_` modifies the tensor **in place**. `x.add_(1)` mutates `x`. `x.add(1)` returns a new tensor.

---

## 🛣️ Career Pathway Sidebar

| Level | Why this lab matters |
|---|---|
| Self-taught | Custom loss functions are built from these primitives |
| Kaggle | Feature engineering is element-wise math at scale |
| ML Engineer interview | "Implement softmax from scratch" uses every op here |
| AI Engineer (LLM) | Tokenizer post-processing is element-wise comparisons |
| Research | New loss functions in papers are element-wise compositions |

---

## 🔧 The 20 Tasks

> Each task has the standard four blocks (**Purpose / code / Expected output / Switches / Output decoded / Troubleshoot**) **plus** an **In plain English** narration with an analogy — so you understand *why* the code does what it does, not just what to type.

---

### Task 1 — Add and subtract

**Purpose:** The simplest element-wise ops.

```python
import torch
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])

print("a + b:", a + b)
print("a - b:", a - b)
print("torch.add(a, b):", torch.add(a, b))
```

**In plain English:**
> "Two length-3 tensors. Add them. Subtract them. Confirm `torch.add(a, b)` returns the same thing as `a + b`."

**Analogy:** Like two columns of receipts being totaled side-by-side. Row 1 of A meets row 1 of B; the answer goes into row 1 of the result. Nothing ever crosses between rows.

**What we're proving:** Element-wise ops are positionally locked. The operator form (`+`) and the function form (`torch.add`) are identical — the function form just gives you a name to import elsewhere.

**Expected output:**

```
a + b: tensor([11., 22., 33.])
a - b: tensor([-9., -18., -27.])
torch.add(a, b): tensor([11., 22., 33.])
```

**Switches**

| Token | Meaning |
|---|---|
| `+` and `-` | Operator forms |
| `torch.add(a, b)` | Function form, identical result |

**Output decoded**

| Line | Meaning |
|---|---|
| Same shape result | Element-wise rule |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Size mismatch | Different shapes triggered broadcasting; see [`dl-broadcasting`](https://github.com/kelvintechnical/dl-broadcasting) |

---

### Task 2 — Multiply and divide

**Purpose:** Don't confuse `*` with `@`.

```python
import torch
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])

print("a * b:", a * b)
print("a / b:", a / b)
```

**In plain English:**
> "Multiply position by position. Divide position by position. This is **not** matrix multiplication."

**Analogy:** `*` is a grocery checkout — quantity × price, per row, totaled per row. `@` (matmul) is a relay race — the inner dimension is the baton handoff. Two completely different operations that look alarmingly similar in code.

**What we're proving:** `*` is the **Hadamard product** (element-wise). `@` is matmul. Mixing them is the #1 silent bug in junior PyTorch code — wrong numbers, no error message.

**Expected output:**

```
a * b: tensor([10., 40., 90.])
a / b: tensor([0.1000, 0.1000, 0.1000])
```

**Switches**

| Token | Meaning |
|---|---|
| `*` | Element-wise multiply (Hadamard product) |
| `/` | Element-wise divide |
| `@` | Matrix multiply (different operation — see [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication)) |

**Output decoded**

| Line | Meaning |
|---|---|
| `[10., 40., 90.]` | Each position multiplied |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Used `*` when you meant matrix multiply | Replace with `@` |

---

### Task 3 — Power and root

**Purpose:** Squaring and rooting show up in MSE loss, regularization, and norms.

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0, 4.0])

print("x ** 2 :", x ** 2)
print("x ** 0.5:", x ** 0.5)
print("sqrt   :", torch.sqrt(x))
```

**In plain English:**
> "Square every element. Take the square root of every element. `x ** 0.5` and `torch.sqrt(x)` give the same result."

**Analogy:** Like a spreadsheet's "apply formula to every cell" — except instead of typing `=A1^2` and dragging down 12 million rows, you write one expression and PyTorch fans it out in parallel.

**What we're proving:** Powers and roots are element-wise. They're the building blocks of MSE loss (square the error), L2 norms (sqrt of sum-of-squares), and many regularizers.

**Expected output:**

```
x ** 2 : tensor([ 1.,  4.,  9., 16.])
x ** 0.5: tensor([1.0000, 1.4142, 1.7321, 2.0000])
sqrt   : tensor([1.0000, 1.4142, 1.7321, 2.0000])
```

**Switches**

| Token | Meaning |
|---|---|
| `** n` | Element-wise power |
| `torch.sqrt(x)` | Square root, same as `x ** 0.5` |

**Output decoded**

| Line | Meaning |
|---|---|
| `[1, 4, 9, 16]` | Each value squared |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `nan` on `sqrt` of negatives | Wrap with `.abs()` first if appropriate |

---

### Task 4 — Comparisons return booleans

**Purpose:** Comparisons are the basis for masking and conditional logic.

```python
import torch
x = torch.tensor([1, 2, 3, 4, 5])

print("x > 3 :", x > 3)
print("x == 3:", x == 3)
print("x.eq(3):", x.eq(3))
```

**In plain English:**
> "Compare every element against 3 with `>` and `==`. The result is a tensor of `True`/`False`, same shape as `x`."

**Analogy:** Like running a litmus test on every cell at once. Each cell either passes (`True`) or doesn't (`False`). The shape of the test result is identical to the shape of what you tested.

**What we're proving:** Comparisons return boolean tensors of the **same shape** as the input. These booleans are the building blocks of masks (Task 5).

**Expected output:**

```
x > 3 : tensor([False, False, False,  True,  True])
x == 3: tensor([False, False,  True, False, False])
x.eq(3): tensor([False, False,  True, False, False])
```

**Switches**

| Token | Meaning |
|---|---|
| `>` | Element-wise greater-than |
| `==` | Element-wise equals |
| `.eq()` | Function form of equals |

**Output decoded**

| Line | Meaning |
|---|---|
| Boolean tensor | Same shape, values are `True` / `False` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Comparing floats fails to match | Floats rarely equal exactly; use `torch.isclose` |

---

### Task 5 — Boolean masking

**Purpose:** Use a boolean tensor to filter values.

```python
import torch
x = torch.tensor([1, 2, 3, 4, 5])
mask = x > 2
print("values > 2:", x[mask])
```

**In plain English:**
> "Build a `True`/`False` mask from `x > 2`. Use it as an index. Only the positions where the mask is `True` come through."

**Analogy:** Like a sieve. The mask is the sieve pattern; the tensor is what you pour through. Whatever lines up with `True` falls through; the rest is filtered out.

**What we're proving:** Boolean indexing returns a **1D tensor** of the values where the mask is `True`. This is how you'd find "all sample errors above threshold" or "all logits above zero" in real code.

**Expected output:**

```
values > 2: tensor([3, 4, 5])
```

**Switches**

| Token | Meaning |
|---|---|
| `mask = x > 2` | Build boolean mask |
| `x[mask]` | Index by the mask to keep only `True` positions |

**Output decoded**

| Line | Meaning |
|---|---|
| Only 3, 4, 5 returned | Mask filtered out positions where `False` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape mismatch on mask | Mask must be same shape as the tensor |

---

### Task 6 — `exp`, `log`, and friends

**Purpose:** These show up inside every loss and activation function.

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0])

print("exp(x):", torch.exp(x))
print("log(x):", torch.log(x))
print("abs(-x):", torch.abs(-x))
```

**In plain English:**
> "Apply `e^x`, then natural log, then absolute value — each one element by element."

**Analogy:** Three different photo filters applied to every pixel in an image simultaneously. The image's dimensions stay the same; only the pixel values are transformed.

**What we're proving:** Math functions are element-wise. They're the building blocks of every activation function and most losses. **Warning:** `log(0) = -inf`. Always add a small epsilon (Task 19) when there's any chance of a zero.

**Expected output:**

```
exp(x): tensor([ 2.7183,  7.3891, 20.0855])
log(x): tensor([0.0000, 0.6931, 1.0986])
abs(-x): tensor([1., 2., 3.])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.exp(x)` | `e` raised to each value |
| `torch.log(x)` | Natural log of each value |
| `torch.abs(x)` | Absolute value |

**Output decoded**

| Line | Meaning |
|---|---|
| `log(1) = 0` | Log identity check |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `log` returns `-inf` | Value was zero; add a small epsilon — `log(x + 1e-9)` |

---

### Task 7 — In-place operations (the underscore rule)

**Purpose:** Save memory and signal mutation clearly.

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0])

print("before:", x)
x.add_(10)
print("after :", x)

y = x.add(100)
print("y     :", y)
print("x     :", x)
```

**In plain English:**
> "`x.add_(10)` mutates `x` in place — the original tensor changes. `x.add(100)` returns a **new** tensor and leaves `x` alone. The trailing underscore is the universal 'in-place' marker."

**Analogy:** Like the difference between "edit document" and "save as new." Underscore = edit. No underscore = save as new. Every mutating method in PyTorch follows this rule: `.add_`, `.mul_`, `.clamp_`, `.zero_`, etc.

**What we're proving:** In-place ops save memory but cannot be used on **leaf tensors with `requires_grad=True`** (PyTorch needs the original for backprop). When in doubt, use the non-underscore version.

**Expected output:**

```
before: tensor([1., 2., 3.])
after : tensor([11., 12., 13.])
y     : tensor([111., 112., 113.])
x     : tensor([11., 12., 13.])
```

**Switches**

| Token | Meaning |
|---|---|
| `x.add_(10)` | In-place add, mutates `x` |
| `x.add(100)` | Returns a new tensor, `x` unchanged |
| Trailing `_` | Universal in-place suffix |

**Output decoded**

| Line | Meaning |
|---|---|
| `x` changed after `add_` | In-place |
| `y` is new, `x` unchanged after `add` | Pure |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `RuntimeError: in-place op on a leaf variable that requires grad` | Cannot mutate leaf tensors with grad; use the non-in-place version |

---

### Task 8 — Clamp values into a range

**Purpose:** Avoid extreme values that destabilize training.

```python
import torch
x = torch.tensor([-3.0, -1.0, 0.0, 5.0, 100.0])

clipped = torch.clamp(x, min=-1.0, max=10.0)
print(clipped)
```

**In plain English:**
> "Clip every value into the range `[-1, 10]`. Anything below `-1` becomes `-1`. Anything above `10` becomes `10`. In-range values are unchanged."

**Analogy:** Like a thermostat with a floor and a ceiling. Outside the floor? Push it up. Above the ceiling? Push it down. Comfortable temperature? Leave it alone.

**What we're proving:** `torch.clamp` is the go-to for **gradient clipping** (the main fix for exploding gradients in RNNs / transformers), pixel range enforcement (`[0, 1]` or `[0, 255]`), and avoiding numerical instability.

**Expected output:**

```
tensor([-1., -1.,  0.,  5., 10.])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.clamp(x, min, max)` | Clip element-wise into `[min, max]` |
| `min=` only | Lower bound only |
| `max=` only | Upper bound only |

**Output decoded**

| Line | Meaning |
|---|---|
| `-3` → `-1`, `100` → `10` | Values outside range got pulled in |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Gradients exploding | Try `torch.clamp` on gradients (gradient clipping) |

---

### Task 9 — Reduce with `sum` and `mean`

**Purpose:** Aggregation is how losses end with a single number.

```python
import torch
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])

print("sum all   :", x.sum())
print("sum dim 0 :", x.sum(dim=0))
print("mean dim 1:", x.mean(dim=1))
```

**In plain English:**
> "Sum every cell into one scalar. Sum down each column (`dim=0`). Mean across each row (`dim=1`). The axis you name is the axis that **disappears**."

**Analogy:** A spreadsheet's "subtotal." `dim=0` is column totals (you keep one row). `dim=1` is row totals (you keep one column). No `dim` at all is the grand total — everything collapses to one cell.

**What we're proving:** Aggregations are how every loss function ends with **a single number**. Without aggregation you'd have one error per sample, and the optimizer wouldn't know what to minimize.

**Expected output:**

```
sum all   : tensor(21.)
sum dim 0 : tensor([5., 7., 9.])
mean dim 1: tensor([2., 5.])
```

**Switches**

| Token | Meaning |
|---|---|
| `.sum()` | Reduce all to scalar |
| `.sum(dim=0)` | Collapse dim 0 |
| `.mean(dim=1)` | Average across dim 1 |

**Output decoded**

| Line | Meaning |
|---|---|
| Scalar result | Full reduction |
| Vector result | One dim removed |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wrong axis lost | `dim=N` is the axis that disappears |

---

### Task 10 — Min, max, argmin, argmax

**Purpose:** Find extreme values and their positions.

```python
import torch
x = torch.tensor([[3, 1, 4],
                  [1, 5, 9]])

print("max all     :", x.max())
print("max dim=1   :", x.max(dim=1))
print("argmax dim=1:", x.argmax(dim=1))
```

**In plain English:**
> "Find the maximum value across each row (`dim=1`). Find **where** the max is (the index). `argmax` gives just the indices."

**Analogy:** Two different questions about a classroom quiz: *"What's the highest score?"* (`max`) and *"Who got it?"* (`argmax`). PyTorch's `.max(dim=1)` answers both at once and returns them as a named tuple.

**What we're proving:** `argmax` is how every classification model picks a "winning class" from its output logits. `argmin` is how nearest-neighbor algorithms find their match.

**Expected output:**

```
max all     : tensor(9)
max dim=1   : torch.return_types.max(values=tensor([4, 9]), indices=tensor([2, 2]))
argmax dim=1: tensor([2, 2])
```

**Switches**

| Token | Meaning |
|---|---|
| `.max(dim=1)` | Returns max values and indices |
| `.argmax(dim=1)` | Returns indices only |

**Output decoded**

| Line | Meaning |
|---|---|
| `indices=tensor([2, 2])` | Max is at column 2 in both rows |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Wanted just the max value | Use `.max(dim=1).values` |

---

### Task 11 — Build mean squared error from scratch

**Purpose:** Real use of element-wise math.

```python
import torch
y_true = torch.tensor([1.0, 2.0, 3.0])
y_pred = torch.tensor([1.5, 2.5, 2.5])

mse = ((y_true - y_pred) ** 2).mean()
print("MSE:", mse.item())

import torch.nn.functional as F
print("F.mse_loss:", F.mse_loss(y_pred, y_true).item())
```

**In plain English:**
> "Subtract predictions from labels (the errors). Square the errors. Average them. That's MSE — and it should match `F.mse_loss` to the last decimal."

**Analogy:** Like measuring how far each student's answer is from correct, squaring to penalize big misses **harder** than small ones, then averaging across all students.

**What we're proving:** Every loss function in deep learning is a **composition of element-wise ops + a reduction**. Knowing the primitives means you can implement any new loss from any paper in five lines.

**Expected output:**

```
MSE: 0.25
F.mse_loss: 0.25
```

**Switches**

| Token | Meaning |
|---|---|
| `(y_true - y_pred) ** 2` | Squared error per sample |
| `.mean()` | Average across samples |
| `F.mse_loss` | PyTorch built-in equivalent |

**Output decoded**

| Line | Meaning |
|---|---|
| Hand version == built-in | You just rebuilt MSE |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Different from built-in | Built-in defaults to `reduction='mean'`, match it |

---

### Task 12 — Floor, ceil, round

**Purpose:** Discretization in tokenization, quantization, image ops.

```python
import torch
x = torch.tensor([1.2, 2.5, 3.8, -1.7])

print("floor:", torch.floor(x))
print("ceil :", torch.ceil(x))
print("round:", torch.round(x))
```

**In plain English:**
> "`floor`: always step down. `ceil`: always step up. `round`: banker's rounding — half to even."

**Analogy:** `floor` is "step **down** the stairs." `ceil` is "step **up** the stairs." `round` is "when you're standing exactly between two steps, go to the **even** one." That's why `round(2.5) == 2` and `round(3.5) == 4`.

**What we're proving:** PyTorch uses **banker's rounding** (also called round-half-to-even), which differs from Excel and from naive Python. This catches people off-guard when porting code between languages.

**Expected output:**

```
floor: tensor([ 1.,  2.,  3., -2.])
ceil : tensor([ 2.,  3.,  4., -1.])
round: tensor([ 1.,  2.,  4., -2.])
```

**Switches**

| Token | Meaning |
|---|---|
| `floor` | Round toward negative infinity |
| `ceil` | Round toward positive infinity |
| `round` | Banker's rounding (round half to even) |

**Output decoded**

| Line | Meaning |
|---|---|
| `round(2.5) = 2` | PyTorch uses banker's rounding |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Off-by-one when expecting `round` to behave like Excel | PyTorch rounds half-to-even, not always up |

---

### Task 13 — Trigonometric functions

**Purpose:** Used in positional encodings (Transformers) and many losses.

```python
import torch
x = torch.tensor([0.0, torch.pi / 2, torch.pi])

print("sin:", torch.sin(x))
print("cos:", torch.cos(x))
```

**In plain English:**
> "`sin(0) = 0`. `sin(π/2) = 1`. `sin(π) ≈ 0`. Floating-point arithmetic turns 'exact zero' into a tiny non-zero number like `8.7e-08`."

**Analogy:** Trigonometry on a wave. PyTorch evaluates each angle and returns the wave's height at that point. The 'almost zero' values are floating-point rounding artifacts — not bugs.

**What we're proving:** Transformer **positional encodings** use `sin` and `cos` of position to give the model a sense of sequence order. Element-wise trig is how Vaswani et al. (2017) encoded position without learnable embeddings.

**Expected output:**

```
sin: tensor([ 0.0000e+00,  1.0000e+00, -8.7423e-08])
cos: tensor([ 1.0000e+00, -4.3711e-08, -1.0000e+00])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.sin(x)` | `sin` of each element (radians) |
| `torch.cos(x)` | `cos` of each element |
| `torch.pi` | Constant for π |

**Output decoded**

| Line | Meaning |
|---|---|
| Near-zero floats | Floating-point rounding noise |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Expected zero, got tiny number | Floating point; use `torch.isclose` |

---

### Task 14 — `where`: element-wise if-else

**Purpose:** Branchless conditional logic.

```python
import torch
x = torch.tensor([1.0, -2.0, 3.0, -4.0])

abs_x = torch.where(x > 0, x, -x)
print(abs_x)
```

**In plain English:**
> "For each position: if `x > 0`, keep `x`; otherwise return `-x`. Result: absolute value, computed with **no if-statement**."

**Analogy:** `torch.where(cond, a, b)` is a million tiny if-else statements running in parallel — one per element. No Python loop. No branching cost. Just one vectorized decision per cell.

**What we're proving:** `where` is "vectorized if-else." This matters on GPUs because actual `if` statements break parallel execution. `where` is how PyTorch keeps everything running at GPU speed.

**Expected output:**

```
tensor([1., 2., 3., 4.])
```

**Switches**

| Token | Meaning |
|---|---|
| `torch.where(cond, a, b)` | Element-wise `cond ? a : b` |

**Output decoded**

| Line | Meaning |
|---|---|
| All positive | Negatives flipped to positives |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Shape mismatch | All three (`cond`, `a`, `b`) must broadcast together |

---

## Task 15 — Human-English Breakdown: Building Activation Functions

The big idea:
> Activation functions like **ReLU**, **Sigmoid**, **Tanh**, and **Softmax** are *just* element-wise math expressions. You can build them by hand using only the operations from Tasks 1–14.

---

### Lab 15a — ReLU by hand

```python
import torch
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
relu = torch.where(x > 0, x, torch.zeros_like(x))
print(relu)
```

**Human English:**
> "Keep positive values. Set negatives to zero."

**Analogy:** A one-way valve. Positive water flows through; negative water gets stopped at zero.

**What we are proving:** ReLU is **one line** of element-wise math. It's not magic — it's a `where`.

---

### Lab 15b — ReLU using `clamp`

```python
import torch
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
relu = torch.clamp(x, min=0.0)
print(relu)
```

**Human English:**
> "Clip the lower bound to zero. No upper bound."

**What we are proving:** Many activations have **multiple equivalent expressions**. Use whichever you find clearest.

---

### Lab 15c — Sigmoid by hand

```python
import torch
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
sigmoid = 1.0 / (1.0 + torch.exp(-x))
print(sigmoid)
```

**Human English:**
> "Map any real number into the open interval `(0, 1)`."

**Analogy:** A "squisher." Very negative numbers get squished near 0; very positive get squished near 1; zero lands exactly at 0.5.

**What we are proving:** Sigmoid is a simple combination of `exp`, `+`, and `/`.

---

### Lab 15d — Sigmoid using built-in

```python
import torch
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(torch.sigmoid(x))
```

**What we are proving:** Built-in matches the hand version (until you hit numerical stability — Lab 15f).

---

### Lab 15e — Tanh by hand

```python
import torch
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
tanh = (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))
print(tanh)
```

**Human English:**
> "Sigmoid's symmetric cousin. Squishes real numbers into the open interval `(-1, 1)`."

**What we are proving:** Tanh is two exponentials and a ratio. Nothing more.

---

### Lab 15f — Numerical safety with sigmoid

```python
import torch
x = torch.tensor([1000.0])
unsafe = 1.0 / (1.0 + torch.exp(-x))
safe = torch.sigmoid(x)
print(unsafe, safe)
```

**Human English:**
> "Try the hand version with a huge input. It returns 1.0 (or breaks). The built-in handles it."

**Analogy:** Your handwritten arithmetic vs. NASA's high-precision math library. Both give you the right answer for small numbers; only one survives extreme values.

**What we are proving:** Built-in `torch.sigmoid` is **numerically stable** for large inputs. Use the built-in in production, the hand version for understanding.

---

### Lab 15g — Softmax by hand

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0])
softmax = torch.exp(x) / torch.exp(x).sum()
print(softmax)
print("sum:", softmax.sum().item())
```

**Human English:**
> "Take `exp` of every element, then divide each by the total. Result sums to 1.0 — it's a probability distribution."

**What we are proving:** Softmax is just **normalized exponentials**. Three lines.

---

### Lab 15h — Numerically safer softmax (max-shift trick)

```python
import torch
x = torch.tensor([1000.0, 1001.0, 1002.0])
shifted = x - x.max()
softmax = torch.exp(shifted) / torch.exp(shifted).sum()
print(softmax)
```

**Human English:**
> "Before computing `exp`, subtract the max. The probabilities don't change, but the largest exponent is now 0 instead of 1002 — so `exp` doesn't overflow."

**Analogy:** Like adjusting the zero point on a thermometer before reading it. Doesn't change the temperature differences; just keeps the numbers in a sane range.

**What we are proving:** Subtracting `x.max()` is the universal trick that makes softmax work on real LLM logits (which can hit 30+).

---

### Lab 15i — Final mental model

Activation functions are **just element-wise expressions**. If you can compose `+`, `*`, `exp`, and `/`, you can build any of them.

Use the built-ins in production — they handle numerical stability. Build them from scratch in lab to understand what's actually happening.

---

### Task 16 — Sign and absolute value

**Purpose:** Used in L1 loss, magnitude calculations.

```python
import torch
x = torch.tensor([-3.0, 0.0, 2.0])
print("sign:", torch.sign(x))
print("abs :", torch.abs(x))
```

**In plain English:**
> "`sign` returns `-1`, `0`, or `+1`. `abs` returns the magnitude."

**Analogy:** `sign` is the answer to "**which direction?**" `abs` is the answer to "**how far?**" Together they tell you everything about a number except its specific value.

**What we're proving:** L1 loss is the mean of `abs(error)`. Its gradient is `sign(error)`. Both are one-line tensor ops — no special "L1 loss layer" needed.

**Expected output:**

```
sign: tensor([-1.,  0.,  1.])
abs : tensor([3., 0., 2.])
```

**Switches**

| Token | Meaning |
|---|---|
| `sign` | `-1`, `0`, or `+1` per element |
| `abs` | Absolute value per element |

**Output decoded**

| Line | Meaning |
|---|---|
| `sign(0) = 0` | Zero is its own sign |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Gradient is zero at the kink | L1 loss is non-smooth at 0; use Huber for stability |

---

### Task 17 — Cumulative sums

**Purpose:** Running totals, common in sequence models.

```python
import torch
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
print("cumsum:", torch.cumsum(x, dim=0))
print("cumprod:", torch.cumprod(x, dim=0))
```

**In plain English:**
> "Running totals. Each output value is the sum of everything to its left, including itself. `cumprod` is the same but with multiplication."

**Analogy:** A bank statement's "running balance." Day 1: `+$1` (balance: `$1`). Day 2: `+$2` (balance: `$3`). Day 3: `+$3` (balance: `$6`). Day 4: `+$4` (balance: `$10`).

**What we're proving:** `cumsum` is essential for **causal attention masks** (triangular), **beam-search probabilities** (multiplying step probabilities), and any "rolling" computation.

**Expected output:**

```
cumsum: tensor([ 1.,  3.,  6., 10.])
cumprod: tensor([ 1.,  2.,  6., 24.])
```

**Switches**

| Token | Meaning |
|---|---|
| `cumsum` | Running sum |
| `cumprod` | Running product |

**Output decoded**

| Line | Meaning |
|---|---|
| `[1, 3, 6, 10]` | `1`, `1+2`, `1+2+3`, `1+2+3+4` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Off-by-one | Returns same length as input, not length + 1 |

---

### Task 18 — Build a stable cross-entropy

**Purpose:** Real LLM training pattern.

```python
import torch

logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 2.0, 0.3]])
target = torch.tensor([0, 1])

shifted = logits - logits.max(dim=1, keepdim=True).values
log_sum_exp = torch.log(torch.exp(shifted).sum(dim=1))
log_probs = shifted - log_sum_exp.unsqueeze(1)

loss = -log_probs[torch.arange(2), target].mean()
print("hand loss:", loss.item())

import torch.nn.functional as F
print("F.cross_entropy:", F.cross_entropy(logits, target).item())
```

**In plain English:**
> "Subtract the max from each row of logits (numerical safety). Compute `log(sum(exp))` per row. Pick the log-prob of the correct class. Negate. Average. That's cross-entropy."

**Analogy:** Like translating a foreign tip percent into dollars on a giant restaurant bill. Shift the decimal first (the max-shift) so your calculator doesn't overflow, then compute, then read off the answer.

**What we're proving:** The **max-shift trick** is how every production LLM computes its loss without `inf` overflow. Your hand-written version should match `F.cross_entropy` to within float precision — that's how you know you understand it.

**Expected output (approx):**

```
hand loss: 0.5076
F.cross_entropy: 0.5076
```

**Switches**

| Token | Meaning |
|---|---|
| Subtracting max | Numerical stability trick |
| `log_sum_exp` | Stable form of `log(sum(exp(x)))` |
| Index trick | Picks the log-prob of the true class per row |

**Output decoded**

| Line | Meaning |
|---|---|
| Matching numbers | Your hand version matches PyTorch's `F.cross_entropy` |

**Troubleshoot**

| Symptom | Fix |
|---|---|
| `nan` loss | Skipped the max-shift; logits were too large |

---

### Task 19 — Debug a `nan` loss (interview classic)

**Purpose:** Recognize the most common production bug.

```python
import torch
x = torch.tensor([0.0, 1.0, 2.0])

bad = torch.log(x)
print("bad:", bad)

good = torch.log(x + 1e-9)
print("good:", good)
```

**In plain English:**
> "`log(0)` is `-inf`. Add a tiny epsilon `1e-9` and `log` returns a sane (very negative) number instead of breaking the whole training run."

**Analogy:** Like a calculator hitting `ERROR` on divide-by-zero — versus a calculator that says `≈ -20`. Same precision, very different downstream behavior. One propagates `nan` through your entire model; the other just reports a number that's effectively negative-infinity but still a *number*.

**What we're proving:** **~90% of `nan`-loss bugs** are `log(0)` or `sqrt(negative)`. Always add epsilon to `log` arguments. Always validate `sqrt` inputs.

**Expected output:**

```
bad: tensor([-inf, 0., 0.6931])
good: tensor([-20.7233, 0.0000, 0.6931])
```

**Switches**

| Token | Meaning |
|---|---|
| `log(0)` | Returns `-inf` |
| `log(x + 1e-9)` | Adds tiny epsilon for safety |

**Output decoded**

| Line | Meaning |
|---|---|
| `-inf` | Mathematical infinity |
| Finite values | After adding epsilon |

> **Interview translation:** *"Why is my loss `nan`?"* → *"Probably `log(0)` or `sqrt(negative)` somewhere. Add epsilon or clamp."*

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Loss is `nan` mid-training | Print intermediate values; usually `log`, `sqrt`, or `0/0` |

---

### Task 20 — Interview scenario: implement focal loss

**Task statement:** *"Implement focal loss from scratch using only element-wise math. Verify against a small example."*

```python
import torch

def focal_loss(logits, target, gamma=2.0):
    p = torch.sigmoid(logits)
    pt = torch.where(target == 1, p, 1 - p)
    return (-((1 - pt) ** gamma) * torch.log(pt + 1e-9)).mean()

logits = torch.tensor([0.5, -1.0, 2.0, -2.0])
target = torch.tensor([1.0, 0.0, 1.0, 0.0])

print("focal loss:", focal_loss(logits, target).item())
```

**In plain English:**
> "Focal loss = cross-entropy × `(1-p)^gamma`. Easy examples (predicted prob close to 1) get a small weight; hard examples (predicted prob close to 0) get a full weight. Helps when classes are imbalanced."

**Analogy:** Like a teacher who gives **extra attention** to students who haven't gotten the concept, and **less attention** to those already getting it right. `gamma` controls how much extra attention the strugglers get.

**What we're proving:** You just built focal loss from scratch — the loss that powered Mask R-CNN and is used in modern object detection. It's literally a one-line modification of cross-entropy.

**Expected output (approx):**

```
focal loss: 0.0245
```

**Step-by-step rationale**

| Step | Why |
|---|---|
| `sigmoid` | Convert logits to probabilities |
| `where(target==1, p, 1-p)` | Pick the predicted prob of the correct class |
| `(1 - pt) ** gamma` | Down-weight easy examples |
| `-log(pt)` | Standard cross-entropy core |
| `.mean()` | Reduce across batch |

**Cleanup**

```bash
rm -f t.pt
```

**Troubleshoot**

| Symptom | Fix |
|---|---|
| Loss negative | You forgot the leading minus sign |

---

## 🔍 Element-wise Op Decision Guide

```
Need to combine two tensors element by element?
  +-- Same shape         -> use the operator directly (+, *, etc.)
  +-- Different shapes   -> broadcasting (dl-broadcasting)
  +-- Need conditional   -> torch.where
  +-- Need bounds        -> torch.clamp

Need to apply a math function to every element?
  +-- exp/log/sqrt/sin/cos/abs/etc.  -> torch.<func>(x)
  +-- Activation funcs               -> torch.sigmoid, torch.relu, torch.tanh

Need to mutate in place?
  +-- Add trailing _ to the method name (x.add_, x.mul_, etc.)
  +-- Never on a leaf tensor with requires_grad=True
```

---

## ✅ Lab Checklist (20 Tasks)

- [ ] 01 Add and subtract tensors
- [ ] 02 Multiply and divide (and tell apart `*` from `@`)
- [ ] 03 Power and square root
- [ ] 04 Comparisons return booleans
- [ ] 05 Boolean masking
- [ ] 06 `exp`, `log`, `abs`
- [ ] 07 In-place ops and the `_` suffix
- [ ] 08 Clamp values into a range
- [ ] 09 Reduce with `sum` and `mean`
- [ ] 10 `min`, `max`, `argmax`
- [ ] 11 Build MSE from scratch
- [ ] 12 `floor`, `ceil`, `round`
- [ ] 13 Trig functions
- [ ] 14 `torch.where` conditional
- [ ] 15 Build ReLU, Sigmoid, Tanh, Softmax by hand
- [ ] 16 Sign and absolute value
- [ ] 17 Cumulative sum and product
- [ ] 18 Stable cross-entropy
- [ ] 19 Debug `nan` from `log(0)`
- [ ] 20 Implement focal loss

---

## ⚠️ Common Pitfalls

| Mistake | Symptom | Fix |
|---|---|---|
| `*` instead of `@` | Wrong math, no error | Element-wise multiply is **not** matmul |
| `log(0)` | `-inf` or `nan` later | Add `1e-9` epsilon |
| In-place on leaf grad tensor | RuntimeError | Use non-in-place version |
| Float equality | Comparisons fail | Use `torch.isclose` |
| Softmax without max-shift | `inf` for large logits | Subtract `x.max()` first |
| `round` doesn't go up at .5 | Wrong number | PyTorch uses banker's rounding |
| Boolean mask wrong shape | Mask error | Mask must broadcast-equal the tensor |

---

## 🎯 Career & Interview Strategy

**Self-learner**
- Repeat Task 15 (activations from scratch) until you can write softmax with max-shift in under 30 seconds.

**Kaggle / portfolio**
- Custom loss functions win competitions. Tasks 18 and 20 are the patterns.

**ML Engineer interview**
- "Implement softmax / cross-entropy / focal loss from scratch" is a top-5 question. You just did all three.

**AI Engineer (LLM)**
- LLM logits are processed with exactly Task 18's stable cross-entropy. The shift-by-max trick is everywhere.

**Research**
- New activations published this year are still combinations of these primitives. Get fluent.

---

## 🔗 Related Labs

| Lab | Connection |
|---|---|
| [`dl-tensors-and-shapes`](https://github.com/kelvintechnical/dl-tensors-and-shapes) | Prerequisite |
| [`dl-broadcasting`](https://github.com/kelvintechnical/dl-broadcasting) | When element-wise meets different shapes |
| [`dl-matrix-multiplication`](https://github.com/kelvintechnical/dl-matrix-multiplication) | The other half of every neural layer |

---

## 👤 Author

**Kelvin R. Tobias**
[kelvinintech.com](https://kelvinintech.com) · [GitHub](https://github.com/kelvintechnical) · [LinkedIn](https://www.linkedin.com/in/kelvin-r-tobias-211949219)
