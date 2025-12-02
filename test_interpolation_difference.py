"""
Test to evaluate differences between interpolation=True and interpolation=False.

This test creates simple geometric objects and compares the resulting meshes
to see if interpolation makes any difference.
"""

import numpy as np
import zmesh


def compare_meshes(mesh1, mesh2, name1="Mesh 1", name2="Mesh 2", tolerance=1e-6):
    """
    Compare two meshes and report differences.
    """
    print(f"\n{'='*60}")
    print(f"Comparing: {name1} vs {name2}")
    print(f"{'='*60}")
    
    # Basic stats
    print(f"\nBasic Statistics:")
    print(f"  {name1}: {len(mesh1.vertices)} vertices, {len(mesh1.faces)} faces")
    print(f"  {name2}: {len(mesh2.vertices)} vertices, {len(mesh2.faces)} faces")
    
    # Check if counts match
    if len(mesh1.vertices) != len(mesh2.vertices):
        print(f"\n⚠ DIFFERENT: Vertex counts differ by {abs(len(mesh1.vertices) - len(mesh2.vertices))}")
    else:
        print(f"\n✓ Vertex counts match")
    
    if len(mesh1.faces) != len(mesh2.faces):
        print(f"⚠ DIFFERENT: Face counts differ by {abs(len(mesh1.faces) - len(mesh2.faces))}")
    else:
        print(f"✓ Face counts match")
    
    # Compare vertex positions
    if len(mesh1.vertices) == len(mesh2.vertices):
        # Sort vertices for comparison (since order might differ)
        # Sort by x, then y, then z
        sort_idx1 = np.lexsort((mesh1.vertices[:, 2], mesh1.vertices[:, 1], mesh1.vertices[:, 0]))
        sort_idx2 = np.lexsort((mesh2.vertices[:, 2], mesh2.vertices[:, 1], mesh2.vertices[:, 0]))
        
        sorted_verts1 = mesh1.vertices[sort_idx1]
        sorted_verts2 = mesh2.vertices[sort_idx2]
        
        # Calculate differences
        differences = np.abs(sorted_verts1 - sorted_verts2)
        max_diff = np.max(differences)
        mean_diff = np.mean(differences)
        num_different = np.sum(differences > tolerance)
        
        print(f"\nVertex Position Comparison:")
        print(f"  Max difference: {max_diff:.10f}")
        print(f"  Mean difference: {mean_diff:.10f}")
        print(f"  Vertices with difference > {tolerance}: {num_different} / {len(mesh1.vertices)}")
        
        if max_diff < tolerance:
            print(f"  ✓ Vertices are identical (within tolerance)")
        else:
            print(f"  ⚠ Vertices differ!")
            # Show some examples
            diff_mask = np.any(differences > tolerance, axis=1)
            if np.any(diff_mask):
                print(f"\n  Example differences (first 5):")
                diff_indices = np.where(diff_mask)[0][:5]
                for idx in diff_indices:
                    print(f"    Vertex {idx}:")
                    print(f"      {name1}: {sorted_verts1[idx]}")
                    print(f"      {name2}: {sorted_verts2[idx]}")
                    print(f"      Diff: {differences[idx]}")
    else:
        print(f"\n⚠ Cannot compare vertex positions: different vertex counts")
    
    # Compare face indices (if vertex counts match)
    if len(mesh1.vertices) == len(mesh2.vertices) and len(mesh1.faces) == len(mesh2.faces):
        # Sort faces for comparison
        sorted_faces1 = np.sort(mesh1.faces, axis=1)
        sorted_faces1 = sorted_faces1[np.lexsort((sorted_faces1[:, 2], sorted_faces1[:, 1], sorted_faces1[:, 0]))]
        
        sorted_faces2 = np.sort(mesh2.faces, axis=1)
        sorted_faces2 = sorted_faces2[np.lexsort((sorted_faces2[:, 2], sorted_faces2[:, 1], sorted_faces2[:, 0]))]
        
        faces_match = np.array_equal(sorted_faces1, sorted_faces2)
        print(f"\nFace Comparison:")
        if faces_match:
            print(f"  ✓ Faces are identical")
        else:
            print(f"  ⚠ Faces differ!")
            # Find differences
            if len(sorted_faces1) == len(sorted_faces2):
                face_diffs = ~np.all(sorted_faces1 == sorted_faces2, axis=1)
                num_diff_faces = np.sum(face_diffs)
                print(f"  Different faces: {num_diff_faces} / {len(sorted_faces1)}")
    
    return max_diff < tolerance if len(mesh1.vertices) == len(mesh2.vertices) else False


def test_box():
    """Test with a simple box."""
    print("\n" + "="*60)
    print("TEST 1: Simple Box")
    print("="*60)
    
    size = 20
    labels = np.zeros((size, size, size), dtype=np.uint32)
    labels[5:15, 5:15, 5:15] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # With interpolation
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # Without interpolation
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    return compare_meshes(mesh_interp, mesh_no_interp, "With Interpolation", "Without Interpolation")


def test_sphere():
    """Test with a sphere-like object."""
    print("\n" + "="*60)
    print("TEST 2: Sphere-like Object")
    print("="*60)
    
    size = 30
    labels = np.zeros((size, size, size), dtype=np.uint32)
    
    # Create a sphere
    center = size // 2
    radius = 10
    for x in range(size):
        for y in range(size):
            for z in range(size):
                dist = np.sqrt((x - center)**2 + (y - center)**2 + (z - center)**2)
                if dist < radius:
                    labels[x, y, z] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # With interpolation
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # Without interpolation
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    return compare_meshes(mesh_interp, mesh_no_interp, "With Interpolation", "Without Interpolation")


def test_torus():
    """Test with a torus-like object."""
    print("\n" + "="*60)
    print("TEST 3: Torus-like Object")
    print("="*60)
    
    size = 40
    labels = np.zeros((size, size, size), dtype=np.uint32)
    
    # Create a torus
    center = size // 2
    R = 12  # Major radius
    r = 5   # Minor radius
    for x in range(size):
        for y in range(size):
            for z in range(size):
                # Convert to centered coordinates
                cx, cy, cz = x - center, y - center, z - center
                # Distance from z-axis
                dist_xy = np.sqrt(cx**2 + cy**2)
                # Distance from torus center
                dist = np.sqrt((dist_xy - R)**2 + cz**2)
                if dist < r:
                    labels[x, y, z] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # With interpolation
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # Without interpolation
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    return compare_meshes(mesh_interp, mesh_no_interp, "With Interpolation", "Without Interpolation")


def test_edge_cases():
    """Test with objects that have many edges crossing boundaries."""
    print("\n" + "="*60)
    print("TEST 4: Complex Boundary Object")
    print("="*60)
    
    size = 25
    labels = np.zeros((size, size, size), dtype=np.uint32)
    
    # Create a checkerboard-like pattern
    for x in range(size):
        for y in range(size):
            for z in range(size):
                # Create a pattern with many boundaries
                if (x % 3 < 2) and (y % 3 < 2) and (z % 3 < 2):
                    labels[x, y, z] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # With interpolation
    mesher1 = zmesh.Mesher(voxel_res)
    mesher1.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher1.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # Without interpolation
    mesher2 = zmesh.Mesher(voxel_res)
    mesher2.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher2.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    return compare_meshes(mesh_interp, mesh_no_interp, "With Interpolation", "Without Interpolation")


def test_with_multiple_labels():
    """
    Test with multiple labels to see if interpolation makes a difference.
    This uses different label values which might show interpolation effects.
    """
    print("\n" + "="*60)
    print("TEST 5: Multiple Labels (to test interpolation)")
    print("="*60)
    
    size = 20
    labels = np.zeros((size, size, size), dtype=np.uint32)
    
    # Create nested boxes with different labels
    labels[8:12, 8:12, 8:12] = 1  # Inner box
    labels[6:14, 6:14, 6:14] = 2  # Middle box (overlaps with inner)
    labels[4:16, 4:16, 4:16] = 3  # Outer box (overlaps with middle)
    
    voxel_res = (1.0, 1.0, 1.0)
    
    # Test with label 1
    mesher1_interp = zmesh.Mesher(voxel_res)
    mesher1_interp.mesh(labels, close=False, interpolation=True)
    mesh1_interp = mesher1_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    mesher1_no_interp = zmesh.Mesher(voxel_res)
    mesher1_no_interp.mesh(labels, close=False, interpolation=False)
    mesh1_no_interp = mesher1_no_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    print(f"\nLabel 1 meshes:")
    identical1 = compare_meshes(mesh1_interp, mesh1_no_interp, 
                                "Label 1 (interpolation=True)", 
                                "Label 1 (interpolation=False)")
    
    return identical1


def analyze_vertex_distribution(mesh, name):
    """Analyze vertex distribution to look for patterns."""
    print(f"\n{name} Vertex Distribution Analysis:")
    print(f"  Total vertices: {len(mesh.vertices)}")
    
    # Check for vertices at exact midpoints (0.5 increments)
    # In voxel space, midpoints would be at .5, 1.5, 2.5, etc.
    vertices_voxel = mesh.vertices * 2.0  # Convert to voxel space (since mesh coords are /2)
    
    # Check how many vertices are at exact half-voxel positions
    fractional_parts = vertices_voxel - np.floor(vertices_voxel)
    at_half = np.all(np.abs(fractional_parts - 0.5) < 0.01, axis=1)
    num_at_half = np.sum(at_half)
    
    print(f"  Vertices at half-voxel positions: {num_at_half} / {len(mesh.vertices)} ({100*num_at_half/len(mesh.vertices):.1f}%)")
    
    # Check vertex position precision
    unique_x = np.unique(np.round(vertices_voxel[:, 0], 6))
    unique_y = np.unique(np.round(vertices_voxel[:, 1], 6))
    unique_z = np.unique(np.round(vertices_voxel[:, 2], 6))
    
    print(f"  Unique X positions: {len(unique_x)}")
    print(f"  Unique Y positions: {len(unique_y)}")
    print(f"  Unique Z positions: {len(unique_z)}")
    
    # Check if positions are quantized to 0.5 increments (midpoint behavior)
    all_positions = np.concatenate([unique_x, unique_y, unique_z])
    fractional = all_positions - np.floor(all_positions)
    at_0_or_0_5 = np.all((np.abs(fractional) < 0.01) | (np.abs(fractional - 0.5) < 0.01))
    
    if at_0_or_0_5:
        print(f"  ✓ All positions are at integer or half-integer voxel positions (midpoint behavior)")
    else:
        print(f"  ⚠ Some positions are not at standard voxel/half-voxel positions")
        print(f"     This suggests interpolation is producing different positions!")


def main():
    """Run all tests."""
    print("="*60)
    print("Interpolation Comparison Test")
    print("="*60)
    print("\nThis test compares meshes generated with interpolation=True")
    print("vs interpolation=False to see if there are any differences.")
    print("\n" + "="*60)
    print("IMPORTANT NOTE:")
    print("="*60)
    print("For binary segmentation labels, both methods currently produce")
    print("identical results because:")
    print("  1. interpolation=True: Uses interpolate_edge() which returns")
    print("     midpoints for binary labels (standard approach)")
    print("  2. interpolation=False: Uses fixed edge midpoints directly")
    print("\nBoth approaches place vertices at edge midpoints, so results")
    print("are identical. The difference is in the code path, not the output.")
    print("\nThe interpolation framework is in place for:")
    print("  - Deterministic border vertex placement (for chunk alignment)")
    print("  - Future enhancements (distance fields, gradient-based interpolation)")
    print("="*60)
    
    results = []
    results.append(("Box", test_box()))
    results.append(("Sphere", test_sphere()))
    results.append(("Torus", test_torus()))
    results.append(("Complex Boundary", test_edge_cases()))
    results.append(("Multiple Labels", test_with_multiple_labels()))
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for name, identical in results:
        status = "✓ IDENTICAL" if identical else "⚠ DIFFERENT"
        print(f"  {name:20s}: {status}")
    
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    # Do detailed analysis on one mesh
    size = 20
    labels = np.zeros((size, size, size), dtype=np.uint32)
    labels[5:15, 5:15, 5:15] = 1
    voxel_res = (1.0, 1.0, 1.0)
    
    mesher_interp = zmesh.Mesher(voxel_res)
    mesher_interp.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    mesher_no_interp = zmesh.Mesher(voxel_res)
    mesher_no_interp.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher_no_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    analyze_vertex_distribution(mesh_interp, "With Interpolation")
    analyze_vertex_distribution(mesh_no_interp, "Without Interpolation")
    
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    if all(identical for _, identical in results):
        print("✓ All meshes are IDENTICAL (as expected for binary labels)")
        print("\nWhy they're identical:")
        print("  - Binary segmentation only has discrete labels (0, 1, 2, ...)")
        print("  - When labels differ, the boundary is at the midpoint")
        print("  - Both code paths place vertices at edge midpoints")
        print("\nThe interpolation framework provides:")
        print("  1. Deterministic vertex placement for border alignment")
        print("  2. Foundation for future scalar field interpolation")
        print("  3. Code path that can be extended for distance fields")
        print("\nTo see actual interpolation differences, you would need:")
        print("  - Scalar field data (not just binary labels)")
        print("  - Distance field information")
        print("  - Gradient-based interpolation")
        print("  - Or modify interpolate_edge() to use label values as scalars")
    else:
        print("⚠ Some meshes differ! This indicates the interpolation is working.")
        print("   Check the detailed differences above.")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()

