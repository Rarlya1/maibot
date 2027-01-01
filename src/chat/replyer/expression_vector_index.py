"""MaiBot v1.4.5 表达候选池：余弦聚类、相关性打分与 MMR 筛选。"""

from numpy.typing import ArrayLike
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from .expression_vector_storage import blocks, normalize

VECTOR_CANDIDATE_HARD_LIMIT = 50
VECTOR_CLUSTER_POOL_SIZE = 16
VECTOR_ITEM_WEIGHT = 0.875
VECTOR_CLUSTER_WEIGHT = 0.125
VECTOR_DIVERSITY_LAMBDA = 0.85


class ExpressionVectorIndex:
    """当前会话可用表达的只读快照，行号对应本次候选顺序。"""

    def __init__(self, texts: List[str], vectors: ArrayLike) -> None:
        self.texts = texts
        self.vectors = normalize(np.asarray(vectors, dtype=np.float32))
        self.labels, self.centers = self._run_kmeans(self.vectors, cluster_count=min(80, len(texts)))

    @staticmethod
    def _repair_empty_cluster_labels(
        labels: np.ndarray,
        similarities: np.ndarray,
        cluster_count: int,
    ) -> np.ndarray:
        """从成员充足的簇中迁移最不匹配的样本，确保每个簇都有成员。"""

        repaired_labels = labels.copy()
        member_counts = np.bincount(repaired_labels, minlength=cluster_count)
        assigned_similarities = (similarities if similarities.ndim == 1
                                 else similarities[np.arange(repaired_labels.shape[0]), repaired_labels])

        for empty_cluster_id in np.flatnonzero(member_counts == 0):
            donor_candidates = np.flatnonzero(member_counts[repaired_labels] > 1)
            if donor_candidates.size == 0:
                raise ValueError("表达向量索引无法为所有聚类分配成员")

            # 只从至少有两个成员的簇迁移，并优先选择最不匹配原中心的样本。
            donor_index = int(
                donor_candidates[np.argmin(assigned_similarities[donor_candidates])]
            )
            source_cluster_id = int(repaired_labels[donor_index])
            repaired_labels[donor_index] = int(empty_cluster_id)
            member_counts[source_cluster_id] -= 1
            member_counts[empty_cluster_id] += 1

        return repaired_labels

    @staticmethod
    def _run_kmeans(
        normalized_vectors: np.ndarray,
        *,
        cluster_count: int,
        seed: int = 20260621,
        max_iter: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """在归一化向量上执行确定性 cosine k-means。"""

        sample_count = normalized_vectors.shape[0]
        if cluster_count > sample_count:
            raise ValueError(
                f"表达向量索引聚类数量超过样本数量: clusters={cluster_count}, samples={sample_count}"
            )

        # k-means++ 只增量更新每个样本到最近已选中心的距离，避免第 k 个中心
        # 再次计算前 k-1 个中心，初始化复杂度由 O(N*K²*D) 降为 O(N*K*D)。
        rng = np.random.default_rng(seed)
        centroid_indices = [int(rng.integers(0, sample_count))]
        closest_distances = 1.0 - normalized_vectors @ normalized_vectors[centroid_indices[0]]
        closest_distances = np.maximum(closest_distances, 0.0)
        closest_distances[centroid_indices[0]] = 0.0
        while len(centroid_indices) < cluster_count:
            total_distance = float(closest_distances.sum())
            if total_distance <= 0:
                selected_indices = set(centroid_indices)
                next_index = next(
                    index for index in range(sample_count) if index not in selected_indices
                )
            else:
                probabilities = closest_distances / total_distance
                next_index = int(rng.choice(sample_count, p=probabilities))
                if next_index in centroid_indices:
                    selected_indices = set(centroid_indices)
                    next_index = next(
                        index for index in range(sample_count) if index not in selected_indices
                    )
            centroid_indices.append(next_index)
            next_distances = 1.0 - normalized_vectors @ normalized_vectors[next_index]
            closest_distances = np.minimum(
                closest_distances,
                np.maximum(next_distances, 0.0),
            )
            closest_distances[centroid_indices] = 0.0
        centroids = normalized_vectors[centroid_indices].copy()
        labels = np.full(sample_count, -1, dtype=np.int32)
        for _ in range(max_iter):
            next_labels = np.empty(sample_count, dtype=np.int32)
            similarities = np.empty(sample_count, dtype=np.float32)
            for part in blocks(sample_count, max(normalized_vectors.shape[1], cluster_count)):
                batch_scores = normalized_vectors[part] @ centroids.T
                batch_labels = np.argmax(batch_scores, axis=1)
                next_labels[part] = batch_labels
                similarities[part] = batch_scores[np.arange(len(batch_labels)), batch_labels]
            next_labels = ExpressionVectorIndex._repair_empty_cluster_labels(
                next_labels,
                similarities,
                cluster_count,
            )
            next_centroids = ExpressionVectorIndex._build_cluster_centers_from_labels(
                normalized_vectors,
                next_labels,
                cluster_count,
            )
            converged = np.array_equal(next_labels, labels)
            labels = next_labels
            centroids = next_centroids
            if converged:
                break

        member_counts = np.bincount(labels, minlength=cluster_count)
        if np.any(member_counts == 0):
            raise ValueError(f"表达向量索引聚类结果存在空簇: counts={member_counts.tolist()}")
        return labels, centroids

    @staticmethod
    def _build_cluster_centers_from_labels(
        normalized_vectors: np.ndarray,
        labels: np.ndarray,
        cluster_count: int,
    ) -> np.ndarray:
        """根据 k-means 标签计算中心向量。"""

        sums = np.zeros((cluster_count, normalized_vectors.shape[1]), dtype=np.float64)
        counts = np.bincount(labels, minlength=cluster_count)
        if np.any(counts == 0):
            raise ValueError("表达向量聚类存在空簇")
        for part in blocks(*normalized_vectors.shape):
            batch = normalized_vectors[part]
            batch_labels = labels[part]
            for cluster_id in np.unique(batch_labels):
                sums[cluster_id] += batch[batch_labels == cluster_id].sum(axis=0, dtype=np.float64)
        return normalize((sums / counts[:, None]).astype(np.float32))

    @staticmethod
    def _select_by_mmr(
        scored_candidates: List[Dict[str, Any]],
        vectors: np.ndarray,
        *,
        limit: int,
    ) -> List[Dict[str, Any]]:
        """用增量向量化 MMR 避免候选池过度集中在同一类表达。"""

        if VECTOR_DIVERSITY_LAMBDA >= 0.999:
            return sorted(scored_candidates, key=lambda item: float(item["score"]), reverse=True)[:limit]
        if not scored_candidates or limit <= 0:
            return []

        candidate_vector_indices = np.fromiter(
            (int(item["vector_index"]) for item in scored_candidates),
            dtype=np.int64,
            count=len(scored_candidates),
        )
        # 只保留候选行号，MMR 按块读取，避免候选池复制整个向量矩阵。
        relevance_scores = np.fromiter(
            (float(item["score"]) for item in scored_candidates),
            dtype=np.float64,
            count=len(scored_candidates),
        )
        selected_mask = np.zeros(len(scored_candidates), dtype=bool)
        max_diversity_penalties = np.empty(len(scored_candidates), dtype=vectors.dtype)
        selected_positions: List[int] = []

        for selection_index in range(min(limit, len(scored_candidates))):
            if selection_index == 0:
                mmr_scores = VECTOR_DIVERSITY_LAMBDA * relevance_scores
            else:
                mmr_scores = VECTOR_DIVERSITY_LAMBDA * relevance_scores - (
                    1.0 - VECTOR_DIVERSITY_LAMBDA
                ) * max_diversity_penalties
            mmr_scores[selected_mask] = float("-inf")
            best_position = int(np.argmax(mmr_scores))
            selected_positions.append(best_position)
            selected_mask[best_position] = True

            # 已计算过的最大重复度不会下降；每轮只需与新选中的表达比较一次。
            selected_vector = vectors[candidate_vector_indices[best_position]]
            similarities_to_new_selection = np.empty(len(scored_candidates), dtype=vectors.dtype)
            for part in blocks(len(scored_candidates), vectors.shape[1]):
                similarities_to_new_selection[part] = vectors[candidate_vector_indices[part]] @ selected_vector
            if selection_index == 0:
                max_diversity_penalties[:] = similarities_to_new_selection
            else:
                np.maximum(
                    max_diversity_penalties,
                    similarities_to_new_selection,
                    out=max_diversity_penalties,
                )

        return [scored_candidates[position] for position in selected_positions]

    def select_candidates(self, query_embedding: Sequence[float], candidate_pool_size: int) -> List[int]:
        """按簇扩充候选，经 MMR 筛选后按相关性返回原始行号。"""
        query_vector = normalize(np.asarray([query_embedding], dtype=np.float32))[0]
        if query_vector.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"表达向量 query 维度与当前索引不一致: "
                f"query={query_vector.shape[0]}, index={self.vectors.shape[1]}"
            )

        cluster_scores = self.centers @ query_vector
        effective_limit = max(1, min(VECTOR_CANDIDATE_HARD_LIMIT, candidate_pool_size))
        indexed_by_cluster: Dict[int, List[int]] = {}
        for index, label in enumerate(self.labels):
            indexed_by_cluster.setdefault(int(label), []).append(index)

        scored_candidates = []
        total_weight = VECTOR_ITEM_WEIGHT + VECTOR_CLUSTER_WEIGHT
        for rank, cluster_id in enumerate(np.argsort(cluster_scores)[::-1], 1):
            cluster_similarity = float(cluster_scores[cluster_id])
            for index in indexed_by_cluster[cluster_id]:
                item_similarity = float(self.vectors[index] @ query_vector)
                score = (
                    item_similarity * VECTOR_ITEM_WEIGHT
                    + cluster_similarity * VECTOR_CLUSTER_WEIGHT
                ) / total_weight
                scored_candidates.append({"vector_index": index, "score": score})
            if rank >= VECTOR_CLUSTER_POOL_SIZE and len(scored_candidates) >= effective_limit:
                break

        selected_matches = self._select_by_mmr(scored_candidates, self.vectors, limit=effective_limit)
        selected_matches.sort(key=lambda item: item["score"], reverse=True)
        return [item["vector_index"] for item in selected_matches]
