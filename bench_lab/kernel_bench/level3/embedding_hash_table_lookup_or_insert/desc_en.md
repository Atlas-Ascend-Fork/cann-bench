# embedding_hash_table_lookup_or_insert Operator API

## 1. Operator Overview

Hash table dynamic lookup/insert operator: Looks up the key value in the hash table. If the value exists, it returns the corresponding value; if not, it inserts the key and returns the default value.

**Main Use Cases**:
- Dynamic feature embedding in recommendation systems
- Online learning for large-scale sparse features
- Management of embedding data in hash table format

**Operator Characteristics**:
- Difficulty level: L3 (HashTable)
- Support for dynamic hash table lookup and insertion
- Only available for Ascend 950PR/Ascend 950DT products

## 2. Operator Definition

### Description

Check whether the key exists in the table based on the key value:
- **Exist: Do not insert the value, return the value at the current position**: Do not insert the value, return the value at the current position.
- **Non-existent: Hash the key, insert the value (default value) after finding the position**: Hash the key, and insert the value (default value) after finding the corresponding position.

### Formula

$$
\text{hash\_idx} = \text{hash}(key) \mod \text{bucket\_size}
$$

$$
\text{values}[i] = \begin{cases}
  \text{table}[\text{hash\_idx}] & \text{if key exists in table} \\
  \text{default\_value} & \text{if key not exists}
\end{cases}
$$

## 3. API Specification

### Prototype

```python
cann_bench.embedding_hash_table_lookup_or_insert(
    Tensor table_handle,
    Tensor keys,
    int bucket_size,
    int embedding_dim,
    str filter_mode="no_filter",
    int filter_freq=0,
    bool default_key_or_value=False,
    int default_key=0,
    float default_value=0.0,
    bool filter_key_flag=False,
    int filter_key=-1
) -> Tensor values
```

### Input Parameters

| Parameter | Type | Description |
|------|------|------|
| table_handle | Tensor | Hash table handle, containing information such as table header address. Shape: [5], dtype: int64 |
| keys | Tensor | Sequence of keys to be looked up/inserted, dtype: int64 |

### Required attributes

| Parameter | Type | Description |
|------|------|------|
| bucket_size | int | Hash table capacity |
| embedding_dim | int | Dimension of the value |

### Optional attributes

| Parameter | Type | Default | Description |
|------|------|--------|------|
| filter_mode | str | "no_filter" | Filter mode, options include "no_filter" or "counter" |
| filter_freq | int | 0 | Filter threshold, used when the counter mode is enabled |
| default_key_or_value | bool | False | True returns the value of default_key; False returns default_value |
| default_key | int | 0 | Default key set by the user |
| default_value | float | 0.0 | Default value set by the user |
| filter_key_flag | bool | False | True enables the filter_key function |
| filter_key | int | -1 | Filter input key, returns default_value when enabled |

### Output

| Parameter | Shape | dtype | Description |
|------|-------|-------|------|
| values | (N, embedding_dim) | float32 | Value found or inserted |

### Data Types

| Input (table_handle) | Input (keys) | Output (values) |
|---------------------|-------------|---------------|
| int64 | int64 | float32 |

### Constraints

- Only available for Ascend 950PR/Ascend 950DT products
- `table_handle` Shape must be [5]
- `keys` For tensors with any shape, as long as they are int64
- `bucket_size` and `embedding_dim` This is a required attribute
- Output `values` Shape: (keys_numel, embedding_dim)

## 4. Accuracy Requirements

The calculated result must be compared element by element with the reference implementation, and the following error thresholds must be met:

| Data Types | Verification method. | rtol | atol |
|---------|---------|------|------|
| float32 | Relative error | 1e-4 | 1e-4 |

## 5. Standard Golden Code

```python
import torch
import numpy as np

"""
PyTorch golden reference implementation of EmbeddingHashTableLookupOrInsert.

Hash table dynamic search/inserting algorithms:
- See if there is a table according to key
- Existence: returns the value of the corresponding position
- does not exist: insert and return the default

Contrast ops-nn EmbeddingHashTableLookupOrInsert
"""
class HashTable:
    """Simple hash table implementation for Golden reference."""
    def __init__(self, bucket_size: int, embedding_dim: int):
        self.bucket_size = bucket_size
        self.embedding_dim = embedding_dim
        # Hash table storage: key -> value
        self.table = {}  # Use dict to simulate the hash table
        # Simulate table_handle with 5 elements
        self.table_handle = np.zeros(5, dtype=np.int64)

    def hash_func(self, key: int) -> int:
        """Simple hash function."""
        return key % self.bucket_size

    def lookup_or_insert(self, key: int, default_value: float = 0.0) -> np.ndarray:
        """Search or insert operation."""
        hash_idx = self.hash_func(key)
        if hash_idx in self.table:
            return self.table[hash_idx]
        else:
            # If not exist, insert default value
            value = np.full(self.embedding_dim, default_value, dtype=np.float32)
            self.table[hash_idx] = value
            return value

def embedding_hash_table_lookup_or_insert(
    table_handle: torch.Tensor,
    keys: torch.Tensor,
    bucket_size: int,
    embedding_dim: int,
    filter_mode: str = "no_filter",
    filter_freq: int = 0,
    default_key_or_value: bool = False,
    default_key: int = 0,
    default_value: float = 0.0,
    filter_key_flag: bool = False,
    filter_key: int = -1
) -> torch.Tensor:
    """
    EmbeddingHashTableLookupOrInsert operator.

    Args:
        table_handle: Hash table handle, shape [5].
        keys: Sequence of keys to be searched/inserted.
        bucket_size: Hash table capacity.
        embedding_dim: Value dimension.
        filter_mode: Filtering pattern.
        filter_freq: Filtering threshold.
        default_key_or_value: Return default_key or default_value.
        default_key: Default key.
        default_value: Default value.
        filter_key_flag: Enable filter_key.
        filter_key: Filtering key.

    Returns:
        values: Value found or inserted, shape (N, embedding_dim).
    """
    # Create a hash table
    hash_table = HashTable(bucket_size, embedding_dim)

    # Process keys
    keys_flat = keys.flatten()
    num_keys = keys_flat.numel()

    # Output values
    values = np.zeros((num_keys, embedding_dim), dtype=np.float32)

    for i, key in enumerate(keys_flat):
        key_val = int(key.item())

        # Functions of filter_key
        if filter_key_flag and key_val == filter_key:
            values[i] = np.full(embedding_dim, default_value, dtype=np.float32)
            continue

        # Search or insert
        result = hash_table.lookup_or_insert(key_val, default_value)
        values[i] = result

    return torch.from_numpy(values)
```

## 6. Additional Information

### Examples

```python
import torch
import cann_bench

# Create a hash table handle
table_handle = torch.zeros(5, dtype=torch.int64, device="npu")

# Keys to be searched
keys = torch.tensor([1, 2, 3, 1, 5], dtype=torch.int64, device="npu")

# Call the operator
values = cann_bench.embedding_hash_table_lookup_or_insert(
    table_handle,
    keys,
    bucket_size=1024,
    embedding_dim=128
)
# Output shape: (5, 128)
```

### Performance baseline reference

Test cases cover different combinations of bucket_size, embedding_dim, and number of keys.

### Related operators

- **EmbeddingHashTableImport**: Hash table import operator
- **EmbeddingHashTableApplyAdamW**: Hash table AdamW optimizer update operator
