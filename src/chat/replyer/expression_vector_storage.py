"""表达向量矩阵的分块读取与归一化。"""

from typing import Iterable
import numpy as np

BLOCK_BYTES = 8 * 1024 * 1024


def blocks(rows: int, dimension: int) -> Iterable[slice]:
    step = max(1, BLOCK_BYTES // max(4, dimension * 4))
    for start in range(0, rows, step):
        yield slice(start, min(rows, start + step))


def normalize(matrix: np.ndarray) -> np.ndarray:
    """按行执行 L2 归一化，不修改调用方数组。"""
    if matrix.ndim != 2:
        raise ValueError("表达向量矩阵必须是二维")
    output = np.empty(matrix.shape, dtype=np.float32)
    for part in blocks(*matrix.shape):
        batch = np.asarray(matrix[part], dtype=np.float32)
        norms = np.sqrt(np.einsum("ij,ij->i", batch, batch))
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("表达向量包含零向量或非有限值")
        np.divide(batch, norms[:, None], out=output[part])
    return output
