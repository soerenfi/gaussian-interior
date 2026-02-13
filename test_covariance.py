"""Test script to verify covariance matrix computation for viser vs gsplat."""

import numpy as np
import torch

# Test quaternion and scale -> covariance conversion
def viser_build_covariances(quats: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Current viser implementation."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    R = np.zeros((len(w), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2*(y*y + z*z)
    R[:, 0, 1] = 2*(x*y - w*z)
    R[:, 0, 2] = 2*(x*z + w*y)
    R[:, 1, 0] = 2*(x*y + w*z)
    R[:, 1, 1] = 1 - 2*(x*x + z*z)
    R[:, 1, 2] = 2*(y*z - w*x)
    R[:, 2, 0] = 2*(x*z - w*y)
    R[:, 2, 1] = 2*(y*z + w*x)
    R[:, 2, 2] = 1 - 2*(x*x + y*y)

    print(f"R shape: {R.shape}, scales shape: {scales.shape}")
    print(f"scales[:, np.newaxis, :] shape: {scales[:, np.newaxis, :].shape}")
    
    # Current (potentially wrong):
    RS_wrong = R * scales[:, np.newaxis, :]  # multiplies rows
    
    # Correct: multiply columns (for R @ diag(s))
    RS_correct = R * scales[:, :, np.newaxis]  # multiplies columns
    
    print(f"\nRS_wrong[0] =\n{RS_wrong[0]}")
    print(f"\nRS_correct[0] =\n{RS_correct[0]}")
    
    # Compare with direct matrix multiplication
    S_diag = np.zeros((len(scales), 3, 3), dtype=np.float32)
    for i in range(len(scales)):
        S_diag[i] = np.diag(scales[i])
    RS_matmul = np.matmul(R, S_diag)
    
    print(f"\nRS_matmul[0] =\n{RS_matmul[0]}")
    print(f"\nDoes RS_wrong == RS_matmul? {np.allclose(RS_wrong, RS_matmul)}")
    print(f"Does RS_correct == RS_matmul? {np.allclose(RS_correct, RS_matmul)}")
    
    covars_wrong = np.matmul(RS_wrong, RS_wrong.transpose(0, 2, 1))
    covars_correct = np.matmul(RS_correct, RS_correct.transpose(0, 2, 1))
    
    return covars_wrong, covars_correct


# Test with a simple case
if __name__ == "__main__":
    # Identity rotation
    quats = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # wxyz
    scales = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    
    print("=" * 60)
    print("Test 1: Identity rotation, anisotropic scale [0.1, 0.2, 0.3]")
    print("=" * 60)
    cov_wrong, cov_correct = viser_build_covariances(quats, scales)
    
    print(f"\nCovariance (wrong method):\n{cov_wrong[0]}")
    print(f"\nCovariance (correct method):\n{cov_correct[0]}")
    print(f"\nExpected (diagonal with s²): [[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.09]]")
    
    # Test with non-identity rotation (45 deg around Z)
    angle = np.pi / 4
    c, s = np.cos(angle/2), np.sin(angle/2)
    quats2 = np.array([[c, 0.0, 0.0, s]], dtype=np.float32)  # 45 deg around Z
    
    print("\n" + "=" * 60)
    print("Test 2: 45° rotation around Z axis")
    print("=" * 60)
    cov_wrong2, cov_correct2 = viser_build_covariances(quats2, scales)
    
    print(f"\nCovariance (wrong method):\n{cov_wrong2[0]}")
    print(f"\nCovariance (correct method):\n{cov_correct2[0]}")
