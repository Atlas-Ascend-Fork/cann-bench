# EmbeddingHashTableLookupOrInsert Operator API

## 1. Operator Overview

Dynamic lookup/insertion operator for direct mapping of hash tables (season- 2 redesign version). The state of the hash table (occupation markers for each
slot and existing embeddings) is treated as**Explicit tensor input**Input: Query key matches
Returns the actual vector stored in the table when a slot is already occupied; when a miss occurs, a deterministic rule is used to "insert" an initialization vector derived from the key. The output also indicates the hit/miss/filter status for each query.
Dynamic feature embedding in the recommendation system (one batch during online serving: the table already has historical data),

**Main Use Cases**:
- Initializing on-site when new features first appear.
  Direct-mapped hashing, slot-level occupancy determination, first-insert-wins within a batch.
- Online learning for large-scale sparse features
- Management of embedding data in hash table format

**Operator Characteristics**:
- Difficulty level: L3 (HashTable)
- Each query key is flattened in C-order.
- Only available for Ascend 950PR/Ascend 950DT products

## 2. Operator Definition

### Description

Yes `keys` (Subscript) `k`(Filter) `i = 0..N-1`):

1. **Filtering**No exploration, no insertion `filter_key_flag=True` And `k == filter_key`The output row is completely 0.
   `flags[i]=0`,**Otherwise, calculate**Hit
2. When (slot is occupied), `slot = k mod bucket_size`:
   - **Miss**:`table_keys[slot] >= 0`When (slot is empty), map the current call to
     `values[i] = table_values[slot]`,`flags[i]=2`.
   - **All unfiltered queries in that slot,**:`table_keys[slot] < 0`Execute insertion for the smallest subscript w
     : Insert vector**(Definition follows),**: Insert vector
     is `init_vector(keys[w])`(See definition below),`flags[w]=1`: The remaining queries in that slot (subscript > w) hit this newly inserted item, returning the same vector.
     The query (subscript > w) hits this newly inserted item, returning the same vector,`flags`=2.

Semantic explanation (design convention, must be implemented this way):
- Occupancy determination is **At the slot level: does not compare whether the key itself is equal (direct-mapped semantics,**Collision means hitting existing content in that slot).
  A collision means hitting the existing content of that slot.
- The visibility of in-batch insertion is determined by the first-insert-wins rule**Completely certain**, independent of the parallel execution order
  Irrelevant (winner = the lowest subscripted value, which can be parallelly determined using scatter-min)
- The persistent update of the table is not returned in the output (stateless evaluation only checks) `values` and `flags`).

### Formula

$$
\text{slot}_i = k_i \bmod \text{bucket\_size}
$$

$$
\text{values}[i] = \begin{cases}
  \mathbf{0} & k_i \text{ is filtered out} \\
  \text{table\_values}[\text{slot}_i] & \text{table\_keys}[\text{slot}_i] \ge 0 \\
  \text{init\_vector}(k_{w(\text{slot}_i)}) & \text{otherwise (} w(s) = \min\{\,i : \text{slot}_i = s,\ i \text{ is not filtered out}\,\}\text{)}
\end{cases}
$$

### init_vector definition (bit-for-bit accurate, must be consistent)

For key `k` (`0 <= k < 2^31`) and component subscripts `j` (`0 <= j < embedding_dim`),
All intermediate values are calculated according to **uint32 is reversed in arithmetic**(i.e., modulo operation of 2 ^ 32):

```text
s    = lo32(k * 2654435761)            # Knuth multiplication hash constant
h_j  = s XOR lo32(j * 2654435769)      # Golden ratio constant
v[j] = float32(h_j & 0x7FF) * 2^-10 - 1.0      # Take the lower 11 bits and map them to [-1, 0.9990234375]
```

`h_j & 0x7FF < 2048`, multiply `2^-10`(exact power of 2) minus 1.0, each step in
Within float32**Exact**, therefore different implementations must be consistent bit-for-bit

**Examples** (`k = 7, embedding_dim = 4`):`s = 1401181143`;
`h = [1401181143, 3451071086, 1877647525, 2300722940]`;
`h & 0x7FF = [983, 622, 165, 1788]`;
`v = [-0.0400390625, -0.392578125, -0.8388671875, 0.74609375]`.

## 3. API Specification

### Prototype

```python
cann_bench.embedding_hash_table_lookup_or_insert(
    Tensor table_keys,
    Tensor table_values,
    Tensor keys,
    int bucket_size,
    int embedding_dim,
    bool filter_key_flag=False,
    int filter_key=-1
) -> (Tensor values, Tensor flags)
```

### Input Parameters

| Parameter | Type | Description |
|------|------|------|
| table_keys | Tensor | shape `[bucket_size]`, int64.`>= 0` Indicate that the slot is occupied`< 0` Indicate an empty slot |
| table_values | Tensor | shape `[bucket_size, embedding_dim]`, float32. Existing embeddings for each slot (empty slots are invalid data and cannot be read into the output) |
| keys | Tensor | Of any shape, int64,**Values are non-negative**. Flattened in C order into N queries |

### Required attributes

| Parameter | Type | Description |
|------|------|------|
| bucket_size | int | Hash table capacity, must equal `table_keys.shape[0]` and `table_values.shape[0]` |
| embedding_dim | int | Value dimension, must equal `table_values.shape[1]` |

### Optional attributes

| Parameter | Type | Default | Description |
|------|------|--------|------|
| filter_key_flag | bool | False | When True is used, filter_key filtering is enabled. |
| filter_key | int | -1 | The filtered key value (only effective when flag=True; effective value is non-negative) |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| values | (N, embedding_dim) | float32 | Hit value / Inserted initial vector / All 0 rows filtered |
| flags | (N,) | int32 | 0 = Filtered, 1 = Insertion performed in this query, 2 = Hit (including newly inserted items within the batch) |

### Data Types

| table_keys | table_values | keys | values | flags |
|------------|--------------|------|--------|-------|
| int64 | float32 | int64 | float32 | int32 |

### Supported range (hard constraints, case will not exceed)

- `bucket_size ∈ [64, 1048576]`;`embedding_dim ∈ [8, 1024]`
- `N = keys.numel ∈ [16, 1048576]`;`N·embedding_dim ≤ 2^28`;
  `bucket_size·embedding_dim ≤ 2^28`
- `keys` Value range. `∈ [0, 2^31 - 1]`;`table_keys` Value range. `∈ [-2^31 + 1, 2^31 - 1]`
- `table_values` For limited float32 (values for this set of cases) `∈ [-10, 10]`No NaN / Inf)
- Only available for Ascend 950PR/Ascend 950DT products

### Constraints

- Output `values` Row order corresponds one-to-one with `keys` C order flattening
- For empty slots `table_values` Rows must not be leaked to any output rows
- Filtered query has no impact on table zero (does not occupy, does not insert, does not participate in first-insert-wins)
- Determination of winners in first-insert-wins within a batch is independent of parallel implementation methods, results must be determined

## 4. Accuracy Requirements

Comparison of calculation results with reference implementations must meet the following thresholds:

| Output | Verification method. | rtol | atol |
|------|---------|------|------|
| values (float32) | Relative error | 1e-4 | 1e-4 |
| flags (int32) | Exact equality per element | — | — |

Note: Three golden value paths (table value gather, exact formula for init_vector, all 0 rows)
There is no rounding freedom in float32, correct implementation can reproduce bit by bit, thresholds can be easily achieved

## 5. Standard Golden Code

```python
import torch

_MASK32 = 0xFFFFFFFF
_KNUTH = 2654435761
_GOLD = 2654435769


def _init_vectors(keys_i64: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """init_vector (k) Batch calculation: keys_i64 [M] int64 -> [M, D] float32 (place-by-place precision)"""
    s = (keys_i64.to(torch.int64) * _KNUTH) & _MASK32                     # lo32
    j = (torch.arange(embedding_dim, dtype=torch.int64) * _GOLD) & _MASK32
    h = torch.bitwise_xor(s.unsqueeze(1), j.unsqueeze(0))
    return (h & 0x7FF).to(torch.float32) * float(2.0 ** -10) - 1.0


def embedding_hash_table_lookup_or_insert(
    table_keys: torch.Tensor,
    table_values: torch.Tensor,
    keys: torch.Tensor,
    bucket_size: int,
    embedding_dim: int,
    filter_key_flag: bool = False,
    filter_key: int = -1,
):
    tk = table_keys.detach().reshape(-1).to(torch.int64)
    tv = table_values.detach().reshape(int(bucket_size), -1).to(torch.float32)
    kq = keys.detach().reshape(-1).to(torch.int64)

    n = kq.numel()
    b = int(bucket_size)
    d = int(embedding_dim)

    values = torch.zeros((n, d), dtype=torch.float32)
    flags = torch.zeros(n, dtype=torch.int32)

    if filter_key_flag:
        filtered = kq == int(filter_key)
    else:
        filtered = torch.zeros(n, dtype=torch.bool)

    active = ~filtered
    slot = torch.where(active, kq % b, torch.zeros_like(kq))
    occupied0 = tk >= 0

    hit0 = active & occupied0[slot]
    values[hit0] = tv[slot[hit0]]
    flags[hit0] = 2

    # Missed: Each empty slot is inserted by the query with the smallest flattened index (first-insert-wins)
    miss = active & ~occupied0[slot]
    if bool(miss.any()):
        idx = torch.nonzero(miss, as_tuple=False).reshape(-1)
        winner = torch.full((b,), n, dtype=torch.int64)
        winner.scatter_reduce_(0, slot[idx], idx, reduce="amin", include_self=True)
        w = winner[slot[idx]]
        values[idx] = _init_vectors(kq[w], d)
        flags[idx] = torch.where(w == idx, 1, 2).to(torch.int32)

    return values, flags
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

bucket_size, embedding_dim = 1024, 128
# Table state is explicitly input: ~ 75% slots occupied
table_keys = torch.randint(-256, 768, (bucket_size,), dtype=torch.int64, device="npu")
table_values = torch.randn(bucket_size, embedding_dim, device="npu")
keys = torch.randint(0, 65536, (4096,), dtype=torch.int64, device="npu")

values, flags = cann_bench.embedding_hash_table_lookup_or_insert(
    table_keys, table_values, keys,
    bucket_size=bucket_size, embedding_dim=embedding_dim)
# values: (4096, 128) float32;  flags: (4096,) int32
```

### Differences from season- 1 version (design changes)

Table content of season- 1 version cannot be passed in (`table_handle` Only handle handles), golden starts from an empty table, output is always
Starting from an empty table, the output is always `default_value` Constant-filled, decoupled from all tensor inputs. This version
changes table state to explicit input, inserts values as key-derived deterministic initial vectors, output depends on all
inputs;`filter_mode/counter、default_key/default_value` dependencies across calls or
attributes that produce constant outputs are removed.

### Related operators

- **EmbeddingHashTableImport**: Hash table import operator
- **EmbeddingHashTableApplyAdamW**: Hash table AdamW optimizer update operator
