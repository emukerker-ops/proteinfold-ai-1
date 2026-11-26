import numpy as np
import torch


def distance_to_3d(distance_matrix):
    """
    거리 행렬을 Classical MDS로 3차원 좌표로 변환
    """

    if isinstance(distance_matrix, torch.Tensor):
        distance_matrix = distance_matrix.detach().cpu().numpy()

    distances = np.asarray(distance_matrix, dtype=np.float64)

    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("거리 행렬은 정사각형이어야 합니다.")

    if not np.isfinite(distances).all():
        raise ValueError("거리 행렬에 유효하지 않은 값이 있습니다.")

    distances = np.maximum((distances + distances.T) / 2, 0)
    np.fill_diagonal(distances, 0)

    n = len(distances)

    if n < 3:
        raise ValueError("3차원 복원에는 최소 3개 잔기가 필요합니다.")

    # 거리 제곱 행렬
    squared = distances ** 2

    # 중심화 행렬
    identity = np.eye(n)
    ones = np.ones((n, n)) / n
    centering = identity - ones

    # Gram matrix
    gram = -0.5 * centering @ squared @ centering

    # 고유값 분해
    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    # 큰 고유값 3개 선택
    indices = np.argsort(eigenvalues)[::-1][:3]

    values = np.maximum(eigenvalues[indices], 0)
    vectors = eigenvectors[:, indices]

    coordinates = vectors @ np.diag(np.sqrt(values))

    return coordinates.astype(np.float32)