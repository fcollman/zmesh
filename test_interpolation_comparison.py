"""
Test script to compare meshes with and without interpolation.

This demonstrates the difference between using linear interpolation
and fixed edge midpoints in marching cubes.
"""

import numpy as np
import zmesh

def compare_interpolation():
    """
    Create a simple test volume and compare meshes with/without interpolation.
    """
    # Create a simple test volume: a box
    size = 20
    labels = np.zeros((size, size, size), dtype=np.uint32)
    labels[5:15, 5:15, 5:15] = 1
    
    voxel_res = (1.0, 1.0, 1.0)
    
    print("Creating meshes with and without interpolation...")
    print("=" * 60)
    
    # Mesh WITH interpolation (default)
    mesher_interp = zmesh.Mesher(voxel_res)
    mesher_interp.mesh(labels, close=False, interpolation=True)
    mesh_interp = mesher_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    # Mesh WITHOUT interpolation (original behavior)
    mesher_no_interp = zmesh.Mesher(voxel_res)
    mesher_no_interp.mesh(labels, close=False, interpolation=False)
    mesh_no_interp = mesher_no_interp.get(1, normals=False, reduction_factor=0, voxel_centered=False)
    
    print(f"\nMesh WITH interpolation:")
    print(f"  Vertices: {len(mesh_interp.vertices)}")
    print(f"  Faces: {len(mesh_interp.faces)}")
    print(f"  Vertex range X: [{mesh_interp.vertices[:, 0].min():.3f}, {mesh_interp.vertices[:, 0].max():.3f}]")
    print(f"  Vertex range Y: [{mesh_interp.vertices[:, 1].min():.3f}, {mesh_interp.vertices[:, 1].max():.3f}]")
    print(f"  Vertex range Z: [{mesh_interp.vertices[:, 2].min():.3f}, {mesh_interp.vertices[:, 2].max():.3f}]")
    
    print(f"\nMesh WITHOUT interpolation:")
    print(f"  Vertices: {len(mesh_no_interp.vertices)}")
    print(f"  Faces: {len(mesh_no_interp.faces)}")
    print(f"  Vertex range X: [{mesh_no_interp.vertices[:, 0].min():.3f}, {mesh_no_interp.vertices[:, 0].max():.3f}]")
    print(f"  Vertex range Y: [{mesh_no_interp.vertices[:, 1].min():.3f}, {mesh_no_interp.vertices[:, 1].max():.3f}]")
    print(f"  Vertex range Z: [{mesh_no_interp.vertices[:, 2].min():.3f}, {mesh_no_interp.vertices[:, 2].max():.3f}]")
    
    # For binary labels, interpolation should produce the same result as midpoints
    # (since we're using midpoint for binary segmentation)
    # But the code path is different, so we can verify it works
    print("\n" + "=" * 60)
    print("Note: For binary segmentation, interpolation uses midpoints,")
    print("so results should be identical. The difference is in the code path.")
    print("=" * 60)
    
    # Check if vertices are the same (they should be for binary labels)
    if len(mesh_interp.vertices) == len(mesh_no_interp.vertices):
        # Sort vertices for comparison
        interp_sorted = np.sort(mesh_interp.vertices.view(np.uint8).reshape(-1))
        no_interp_sorted = np.sort(mesh_no_interp.vertices.view(np.uint8).reshape(-1))
        
        if np.array_equal(interp_sorted, no_interp_sorted):
            print("\n✓ Vertices are identical (as expected for binary labels)")
        else:
            print("\n⚠ Vertices differ (unexpected for binary labels)")
            diff = np.abs(mesh_interp.vertices - mesh_no_interp.vertices)
            print(f"  Max difference: {diff.max():.6f}")
    else:
        print(f"\n⚠ Different number of vertices: {len(mesh_interp.vertices)} vs {len(mesh_no_interp.vertices)}")
    
    return mesh_interp, mesh_no_interp


if __name__ == "__main__":
    mesh_interp, mesh_no_interp = compare_interpolation()
    print("\n✓ Comparison complete!")

