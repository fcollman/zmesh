"""
Test for verifying border vertex alignment between adjacent meshes.

This test ensures that when two volumes are meshed with one voxel overlap,
the vertices on the shared border align precisely.
"""

import numpy as np
import zmesh
import pytest


def find_border_vertices(mesh, border_axis, border_value, tolerance=1e-6):
    """
    Find vertices that lie on a specific border plane.
    
    Args:
        mesh: zmesh.Mesh object
        border_axis: 0 (x), 1 (y), or 2 (z) axis
        border_value: The coordinate value on that axis
        tolerance: Tolerance for considering a vertex on the border
    
    Returns:
        Array of vertices on the border, sorted by coordinates
    """
    vertices = mesh.vertices
    # Find vertices on the border plane
    mask = np.abs(vertices[:, border_axis] - border_value) < tolerance
    border_verts = vertices[mask]
    
    # Sort by coordinates for comparison
    # Sort by the other two axes
    if border_axis == 0:
        sort_keys = (border_verts[:, 1], border_verts[:, 2])
    elif border_axis == 1:
        sort_keys = (border_verts[:, 0], border_verts[:, 2])
    else:  # border_axis == 2
        sort_keys = (border_verts[:, 0], border_verts[:, 1])
    
    # Get sorted indices
    sort_idx = np.lexsort(sort_keys)
    return border_verts[sort_idx]


def test_border_alignment_x_axis():
    """
    Test border vertex alignment along the X axis with one voxel overlap.
    """
    # Create a volume: 20x20x20 with a box inside
    size = 20
    volume1 = np.zeros((size, size, size), dtype=np.uint32)
    volume1[1:-1, 1:-1, 1:-1] = 1
    
    # Create two overlapping volumes along X axis
    # Volume 1: x=0 to x=11 (12 voxels, with overlap of 1)
    # Volume 2: x=10 to x=19 (10 voxels, with overlap of 1)
    chunk1 = volume1[0:12, :, :].copy()
    chunk2 = volume1[10:20, :, :].copy()
    
    # Mesh both chunks
    voxel_res = (1.0, 1.0, 1.0)
    
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(chunk1, close=False)
    mesh1 = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(chunk2, close=False)
    mesh2 = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # The border plane is at x = 10 (in global volume coordinates)
    # Chunk1 vertices are in local coordinates [0, 12] (same as global)
    # Chunk2 vertices are in local coordinates [0, 10], need to add offset 10 for global
    # The shared border is at x = 10 (global) = x=10 (chunk1 local) = x=0 (chunk2 local)
    
    chunk2_offset = np.array([10.0, 0.0, 0.0])  # Offset to convert chunk2 to global coordinates
    
    # Find border vertices
    # Chunk1: border at x=10 (right edge)
    border_verts1 = find_border_vertices(mesh1, border_axis=0, border_value=10.0, tolerance=0.1)
    # Chunk2: border at x=0 in local coordinates (left edge), then transform to global
    border_verts2_local = find_border_vertices(mesh2, border_axis=0, border_value=0.0, tolerance=0.1)
    border_verts2 = border_verts2_local + chunk2_offset  # Transform to global coordinates
    
    # Both should have border vertices
    assert len(border_verts1) > 0, f"Mesh1 should have border vertices at x=10. Found {len(border_verts1)}. Vertex x range: [{mesh1.vertices[:, 0].min() if len(mesh1.vertices) > 0 else 'N/A'}, {mesh1.vertices[:, 0].max() if len(mesh1.vertices) > 0 else 'N/A'}]"
    assert len(border_verts2) > 0, f"Mesh2 should have border vertices at x=0 (local). Found {len(border_verts2)}. Vertex x range (local): [{mesh2.vertices[:, 0].min() if len(mesh2.vertices) > 0 else 'N/A'}, {mesh2.vertices[:, 0].max() if len(mesh2.vertices) > 0 else 'N/A'}]"
    
    # Compare vertices: border vertices should align
    # We need to match vertices based on y and z coordinates
    # Create a mapping of (y, z) -> vertex from mesh2 (in global coordinates)
    vert2_map = {}
    for vert in border_verts2:
        key = (round(vert[1], 6), round(vert[2], 6))  # Round to avoid floating point issues
        if key not in vert2_map:
            vert2_map[key] = []
        vert2_map[key].append(vert)
    
    # Check that corresponding vertices align
    aligned_count = 0
    mismatches = []
    
    for vert1 in border_verts1:
        key = (round(vert1[1], 6), round(vert1[2], 6))
        if key in vert2_map:
            # Check if any vertex from mesh2 matches
            matched = False
            for vert2 in vert2_map[key]:
                # Check if x coordinates match (they should both be at the border)
                # and y, z coordinates match
                dist = np.linalg.norm(vert1 - vert2)
                if dist < 1e-5:  # Very tight tolerance
                    aligned_count += 1
                    matched = True
                    break
            if not matched:
                # Find closest vertex
                min_dist = float('inf')
                for vert2 in vert2_map[key]:
                    dist = np.linalg.norm(vert1 - vert2)
                    if dist < min_dist:
                        min_dist = dist
                mismatches.append((vert1, min_dist))
    
    # All border vertices should align within tolerance
    assert len(mismatches) == 0, \
        f"Found {len(mismatches)} mismatched border vertices. First mismatch distance: {mismatches[0][1] if mismatches else 'N/A'}"


def test_border_alignment_y_axis():
    """
    Test border vertex alignment along the Y axis with one voxel overlap.
    """
    size = 20
    volume1 = np.zeros((size, size, size), dtype=np.uint32)
    volume1[1:-1, 1:-1, 1:-1] = 1
    
    # Create two overlapping volumes along Y axis
    chunk1 = volume1[:, 0:12, :].copy()
    chunk2 = volume1[:, 10:20, :].copy()
    
    voxel_res = (1.0, 1.0, 1.0)
    
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(chunk1, close=False)
    mesh1 = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(chunk2, close=False)
    mesh2 = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    chunk2_offset = np.array([0.0, 10.0, 0.0])  # Offset to convert chunk2 to global coordinates
    
    # Find border vertices: chunk1 at y=10 (right edge), chunk2 at y=0 (left edge, local)
    border_verts1 = find_border_vertices(mesh1, border_axis=1, border_value=10.0, tolerance=0.1)
    border_verts2_local = find_border_vertices(mesh2, border_axis=1, border_value=0.0, tolerance=0.1)
    border_verts2 = border_verts2_local + chunk2_offset  # Transform to global coordinates
    
    assert len(border_verts1) > 0, f"Mesh1 should have border vertices at y=10"
    assert len(border_verts2) > 0, f"Mesh2 should have border vertices at y=0 (local)"
    
    # Match vertices
    vert2_map = {}
    for vert in border_verts2:
        key = (round(vert[0], 6), round(vert[2], 6))
        if key not in vert2_map:
            vert2_map[key] = []
        vert2_map[key].append(vert)
    
    mismatches = []
    for vert1 in border_verts1:
        key = (round(vert1[0], 6), round(vert1[2], 6))
        if key in vert2_map:
            matched = False
            for vert2 in vert2_map[key]:
                dist = np.linalg.norm(vert1 - vert2)
                if dist < 1e-5:
                    matched = True
                    break
            if not matched:
                min_dist = min(np.linalg.norm(vert1 - vert2) for vert2 in vert2_map[key])
                mismatches.append((vert1, min_dist))
    
    assert len(mismatches) == 0, \
        f"Found {len(mismatches)} mismatched border vertices along Y axis"


def test_border_alignment_z_axis():
    """
    Test border vertex alignment along the Z axis with one voxel overlap.
    """
    size = 20
    volume1 = np.zeros((size, size, size), dtype=np.uint32)
    volume1[1:-1, 1:-1, 1:-1] = 1
    
    # Create two overlapping volumes along Z axis
    chunk1 = volume1[:, :, 0:12].copy()
    chunk2 = volume1[:, :, 10:20].copy()
    
    voxel_res = (1.0, 1.0, 1.0)
    
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(chunk1, close=False)
    mesh1 = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(chunk2, close=False)
    mesh2 = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    chunk2_offset = np.array([0.0, 0.0, 10.0])  # Offset to convert chunk2 to global coordinates
    
    # Find border vertices: chunk1 at z=10 (right edge), chunk2 at z=0 (left edge, local)
    border_verts1 = find_border_vertices(mesh1, border_axis=2, border_value=10.0, tolerance=0.1)
    border_verts2_local = find_border_vertices(mesh2, border_axis=2, border_value=0.0, tolerance=0.1)
    border_verts2 = border_verts2_local + chunk2_offset  # Transform to global coordinates
    
    assert len(border_verts1) > 0, f"Mesh1 should have border vertices at z=10"
    assert len(border_verts2) > 0, f"Mesh2 should have border vertices at z=0 (local)"
    
    # Match vertices
    vert2_map = {}
    for vert in border_verts2:
        key = (round(vert[0], 6), round(vert[1], 6))
        if key not in vert2_map:
            vert2_map[key] = []
        vert2_map[key].append(vert)
    
    mismatches = []
    for vert1 in border_verts1:
        key = (round(vert1[0], 6), round(vert1[1], 6))
        if key in vert2_map:
            matched = False
            for vert2 in vert2_map[key]:
                dist = np.linalg.norm(vert1 - vert2)
                if dist < 1e-5:
                    matched = True
                    break
            if not matched:
                min_dist = min(np.linalg.norm(vert1 - vert2) for vert2 in vert2_map[key])
                mismatches.append((vert1, min_dist))
    
    assert len(mismatches) == 0, \
        f"Found {len(mismatches)} mismatched border vertices along Z axis"


def test_border_alignment_all_axes():
    """
    Test border vertex alignment with multiple overlapping chunks along all axes.
    """
    size = 30
    volume = np.zeros((size, size, size), dtype=np.uint32)
    volume[2:-2, 2:-2, 2:-2] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # Create 4 chunks: two along X, two along Y
    # Chunk positions:
    # [0:16] and [15:30] along X
    # [0:16] and [15:30] along Y
    # All with overlap of 1 voxel
    
    chunks = [
        (volume[0:16, 0:16, :], "chunk_00"),  # Bottom-left
        (volume[15:30, 0:16, :], "chunk_10"),  # Bottom-right
        (volume[0:16, 15:30, :], "chunk_01"),  # Top-left
        (volume[15:30, 15:30, :], "chunk_11"),  # Top-right
    ]
    
    meshes = {}
    for chunk_data, name in chunks:
        mesher = zmesh.Mesher(voxel_res)
        mesher.mesh(chunk_data, close=False)
        mesh = mesher.get(1, normals=False, reduction_factor=0, voxel_centered=False)
        meshes[name] = mesh
    
    # Check alignment at x=15 border between chunk_00 and chunk_10
    border_00 = find_border_vertices(meshes["chunk_00"], 0, 15.0, tolerance=0.01)
    border_10 = find_border_vertices(meshes["chunk_10"], 0, 15.0, tolerance=0.01)
    
    if len(border_00) > 0 and len(border_10) > 0:
        vert_10_map = {}
        for vert in border_10:
            key = (round(vert[1], 6), round(vert[2], 6))
            vert_10_map.setdefault(key, []).append(vert)
        
        mismatches = []
        for vert in border_00:
            key = (round(vert[1], 6), round(vert[2], 6))
            if key in vert_10_map:
                if not any(np.linalg.norm(vert - v2) < 1e-5 for v2 in vert_10_map[key]):
                    min_dist = min(np.linalg.norm(vert - v2) for v2 in vert_10_map[key])
                    mismatches.append(min_dist)
        
        assert len(mismatches) == 0, \
            f"X-border alignment failed: {len(mismatches)} mismatches"
    
    # Check alignment at y=15 border between chunk_00 and chunk_01
    border_00_y = find_border_vertices(meshes["chunk_00"], 1, 15.0, tolerance=0.01)
    border_01_y = find_border_vertices(meshes["chunk_01"], 1, 15.0, tolerance=0.01)
    
    if len(border_00_y) > 0 and len(border_01_y) > 0:
        vert_01_map = {}
        for vert in border_01_y:
            key = (round(vert[0], 6), round(vert[2], 6))
            vert_01_map.setdefault(key, []).append(vert)
        
        mismatches = []
        for vert in border_00_y:
            key = (round(vert[0], 6), round(vert[2], 6))
            if key in vert_01_map:
                if not any(np.linalg.norm(vert - v2) < 1e-5 for v2 in vert_01_map[key]):
                    min_dist = min(np.linalg.norm(vert - v2) for v2 in vert_01_map[key])
                    mismatches.append(min_dist)
        
        assert len(mismatches) == 0, \
            f"Y-border alignment failed: {len(mismatches)} mismatches"


if __name__ == "__main__":
    print("Running border alignment tests...")
    test_border_alignment_x_axis()
    print("✓ X-axis test passed")
    test_border_alignment_y_axis()
    print("✓ Y-axis test passed")
    test_border_alignment_z_axis()
    print("✓ Z-axis test passed")
    test_border_alignment_all_axes()
    print("✓ All axes test passed")
    print("\nAll tests passed!")

