import numpy as np
import trimesh
import networkx as nx
from scipy.ndimage import label
import os
import manifold3d
import subprocess
import sys

def voxelize_mesh(mesh_path, pitch=0.05):
    """Loads an OBJ and converts it to a solid boolean voxel grid."""
    if not os.path.exists(mesh_path):
        print(f"No OBJ found at {mesh_path}, generating a test block...")
        mesh = trimesh.creation.box(extents=(3, 3, 3))
    else:
        print(f"Loading {mesh_path}...")
        mesh = trimesh.load(mesh_path, force='mesh')
        
    print(f"Voxelizing mesh at pitch={pitch} (This may take a moment)...")
    voxelized = mesh.voxelized(pitch=pitch).fill()
    # Fill any hollow inside space to make a solid block
    voxel_grid = voxelized.matrix

    print(f"Voxel grid shape: {voxel_grid.shape}")
    
    return mesh, voxel_grid, voxelized.transform, pitch

def generate_parts(voxel_grid, cx, cy, cz, kw, sw, h):
    """
    Parametric generator for a 3-part interlocking Burr puzzle joint.
    - Part 1 (Key): A vertical shaft sliding out +Z.
    - Part 2 (Slider): A C-shaped clamp sliding out +X, blocked by P1.
    - Part 3 (Shell): The remainder of the object.
    """
    shape = voxel_grid.shape
    part_grid = np.zeros(shape, dtype=np.uint8)
    
    # Initialize all solid space as Part 3
    part_grid[voxel_grid] = 3
    
    # -------------------------------------------------------------
    # Create Part 2 (The Slider). Moves in +X.
    # It bypasses Part 1 on the +Y side, but hooks behind it on the -X side.
    # We use explicit slicing instead of massive memory boolean logic.
    # -------------------------------------------------------------
    p2_x_min, p2_x_max = max(0, cx - kw - sw), shape[0]
    p2_y_min, p2_y_max = max(0, cy + kw + 1), min(shape[1], cy + kw + sw + 1)
    p2_z_min, p2_z_max = max(0, cz - h), min(shape[2], cz + h + 1)
    
    mask2_main = voxel_grid[p2_x_min:p2_x_max, p2_y_min:p2_y_max, p2_z_min:p2_z_max]
    part_grid[p2_x_min:p2_x_max, p2_y_min:p2_y_max, p2_z_min:p2_z_max][mask2_main] = 2

    # Part 2 Hook
    p2h_x_min, p2h_x_max = max(0, cx - kw - sw), max(0, cx - kw)
    p2h_y_min, p2h_y_max = max(0, cy - kw), min(shape[1], cy + kw + 1)
    
    mask2_hook = voxel_grid[p2h_x_min:p2h_x_max, p2h_y_min:p2h_y_max, p2_z_min:p2_z_max]
    part_grid[p2h_x_min:p2h_x_max, p2h_y_min:p2h_y_max, p2_z_min:p2_z_max][mask2_hook] = 2

    # -------------------------------------------------------------
    # Create Part 1 (The Key). Moves in +Z.
    # Overwrites P2 and P3 to ensure it acts as the locking pin.
    # -------------------------------------------------------------
    p1_x_min, p1_x_max = max(0, cx - kw), min(shape[0], cx + kw + 1)
    p1_y_min, p1_y_max = max(0, cy - kw), min(shape[1], cy + kw + 1)
    p1_z_min, p1_z_max = max(0, cz - h), shape[2]
            
    mask1 = voxel_grid[p1_x_min:p1_x_max, p1_y_min:p1_y_max, p1_z_min:p1_z_max]
    part_grid[p1_x_min:p1_x_max, p1_y_min:p1_y_max, p1_z_min:p1_z_max][mask1] = 1

    # Extract bounding box roughly enclosing Parts 1 & 2 to speed up DBG search
    # Needs a 1-voxel pad to capture adjacent blocking voxels of Part 3
    roi_bounds = (
        max(0, cx - kw - sw - 1), 
        min(shape[0], p1_x_max + 1),
        max(0, cy - kw - 1), 
        min(shape[1], p2_y_max + 1),
        max(0, cz - h - 1), 
        shape[2]
    )

    return part_grid, roi_bounds

def validate_parts(part_grid):
    """
    Ensures all 3 parts exist and are physically contiguous (no disconnected floating chunks).
    This matches the 'Connected' constraint in DESIA Section 4.1.
    """
    for p in [1, 2, 3]:
        mask = (part_grid == p)
        if not np.any(mask):
            return False # Part was entirely clipped outside the mesh
            
        # Coarse-to-fine variable resolution check to massively increase efficiency
        # We downsample by step=2 first. If it's a huge part (Part 3), this speeds it up 8x
        step = 2 
        mask_downsampled = mask[::step, ::step, ::step]
        
        if not np.any(mask_downsampled):
            mask_downsampled = mask # Fallback if part disappears entirely during downsampling
            
        structure = np.ones((3, 3, 3), dtype=int)
        _, num_features = label(mask_downsampled, structure=structure)
        
        if num_features > 1:
            # Revert to full resolution bounding if small joints disconnect artificially
            # Very fast fallback as this rarely triggers on the global mesh body
            if np.sum(mask_downsampled) < 100:
                _, num_features_full = label(mask, structure=structure)
                if num_features_full > 1:
                    return False
            else:
                return False
                
    return True

def build_dbgs(part_grid, roi_bounds=None):
    """Builds the 6 Directional Blocking Graphs (DBGs)."""
    directions = {
        '+x': (1, 0, 0), '-x': (-1, 0, 0),
        '+y': (0, 1, 0), '-y': (0, -1, 0),
        '+z': (0, 0, 1), '-z': (0, 0, -1)
    }
    
    dbgs = {d: nx.DiGraph() for d in directions}
    
    # Extract Region of Interest bounding box for huge efficiency gain (if provided)
    if roi_bounds is not None:
        px_min, px_max, py_min, py_max, pz_min, pz_max = roi_bounds
        sub_grid = part_grid[px_min:px_max, py_min:py_max, pz_min:pz_max]
    else:
        sub_grid = part_grid

    parts = np.unique(part_grid[part_grid > 0])
    
    for d in directions:
        dbgs[d].add_nodes_from(parts)

    for d, (dx, dy, dz) in directions.items():
        slice_A, slice_B = [slice(None)] * 3, [slice(None)] * 3
        for i, delta in enumerate([dx, dy, dz]):
            if delta == 1:
                slice_A[i], slice_B[i] = slice(0, -1), slice(1, None)
            elif delta == -1:
                slice_A[i], slice_B[i] = slice(1, None), slice(0, -1)
                
        grid_A = sub_grid[tuple(slice_A)]
        grid_B = sub_grid[tuple(slice_B)]
        
        contacts = (grid_A > 0) & (grid_B > 0) & (grid_A != grid_B)
        pairs = np.unique(np.vstack((grid_A[contacts], grid_B[contacts])).T, axis=0)
        
        for a, b in pairs:
            dbgs[d].add_edge(a, b) # B blocks A from moving in direction D
            
    return dbgs

def test_interlocking(dbgs, key_id=1):
    """
    DESIA Section 3.2: Tarjan's Strongly Connected Components (SCC) test.
    An assembly is completely interlocking IF AND ONLY IF:
    Exactly one part (The Key) can move in exactly one direction. Everything else is deadlocked.
    """
    movable_directions = []
    
    for d, graph in dbgs.items():
        # Condense the graph using Tarjan's SCCs
        condensed = nx.condensation(graph)
        
        # Any SCC with out_degree == 0 is completely unblocked in this direction
        unblocked_sccs = [n for n in condensed.nodes() if condensed.out_degree(n) == 0]
        
        if len(unblocked_sccs) == 1:
            scc_members = condensed.nodes[unblocked_sccs[0]]['members']
            if len(scc_members) == len(graph.nodes):
                # 1 massive SCC cycle -> total deadlock. This is GOOD (except for the key).
                continue 
            elif len(scc_members) == 1 and list(scc_members)[0] == key_id:
                # The Key is isolated and unblocked.
                movable_directions.append(d)
            elif len(scc_members) == len(graph.nodes) - 1 and key_id not in scc_members:
                # The complement of the Key is unblocked. 
                # This is the exact same motion as the Key moving in the opposite direction!
                pass
            else:
                return False # A non-key part (or group of parts) is able to slide out
        elif len(unblocked_sccs) > 1:
            return False # Assembly falls apart into multiple pieces

    if len(movable_directions) == 1:
        return True # Perfect interlocking assembly!
    else:
        return False # Deadlock (0 movable) or too loose (>1 movable)

def explore_interlocking_designs(voxel_grid, max_trials=1000):
    """
    Explores the parameter space of the joint (location, width, thickness, height)
    until a configuration passes all topological and graph-theory constraints.
    """
    print("\n--- Starting Iterative Design Search ---")
    
    # Get bounding limits of the object to spawn joints inside it
    coords = np.argwhere(voxel_grid)
    if len(coords) == 0:
        return None
    min_c, max_c = coords.min(axis=0), coords.max(axis=0)
    
    for trial in range(1, max_trials + 1):
        print(f"Trial {trial}/{max_trials}... searching...")
        # 1. Randomize parameters (Ensuring padding so the joint is inside the mesh)
        try:
            print(f"max_c: {max_c}, min_c: {min_c}")
            kw = np.random.randint(1, max(3, (max_c[0]-min_c[0])//8))
            sw = np.random.randint(1, max(3, (max_c[1]-min_c[1])//8))
            h  = np.random.randint(2, max(4, (max_c[2]-min_c[2])//6))
            
            pad = kw + sw + 2
            cx = np.random.randint(min_c[0] + pad, max_c[0] - pad)
            cy = np.random.randint(min_c[1] + pad, max_c[1] - pad)
            cz = np.random.randint(min_c[2] + h + 1, max_c[2] - h - 1)
        except ValueError:
            print("Object too small for this voxel resolution. Decrease the pitch.")
            return None

        # 2. Generate
        part_grid, roi_bounds = generate_parts(voxel_grid, cx, cy, cz, kw, sw, h)
        
        # 3. Test Topology (Are parts disconnected?)
        if not validate_parts(part_grid):
            continue
            
        # 4. Build Graphs focused heavily on the local joint region
        dbgs = build_dbgs(part_grid, roi_bounds)
        
        # 5. Math Test
        is_interlocked = test_interlocking(dbgs, key_id=1)
        
        if trial % 50 == 0:
            print(f"Trial {trial}/{max_trials}... searching...")
            
        if is_interlocked:
            print(f"\nSUCCESS! Found interlocking solution at Trial {trial}.")
            print(f"Params used: Center=({cx},{cy},{cz}), Key Width={kw}, Slider Width={sw}, Height={h}")
            return part_grid
            
    print(f"\nFailed to find a valid solution after {max_trials} trials.")
    print("Try a higher resolution (lower pitch) or a simpler object shape.")
    return None

def export_parts(part_grid, transform, prefix, original_mesh):
    """Exports the successful configuration to OBJ files using fast CSG Booleans."""

    parts = np.unique(part_grid[part_grid > 0])
    print(f"\nExporting {len(parts)} interlocked parts to smoothed OBJ files...")
    
    # Try to heal the original mesh if it's broken (preventing "Not all meshes are volumes!")
    if not original_mesh.is_volume:
        try:
            import pymeshlab
        except ImportError:
            import subprocess
            import sys
            print("\nInstalling PyMeshLab backend. This repairs non-watertight geometries automatically...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pymeshlab"])
            import pymeshlab
            
        print("\nAutomatic topological healing via Poisson Surface Reconstruction...")
        ms = pymeshlab.MeshSet()
        # Transfer the current mesh directly to pymeshlab
        ms.add_mesh(pymeshlab.Mesh(original_mesh.vertices, original_mesh.faces))
        # Mathematically wrap the non-manifold soup into a mathematically perfect watertight volume
        ms.generate_surface_reconstruction_screened_poisson(depth=8)
        
        m_reconstructed = ms.current_mesh()
        original_mesh = trimesh.Trimesh(vertices=m_reconstructed.vertex_matrix(), faces=m_reconstructed.face_matrix())
    
    # Construct exact blocky tools for the joint cuts
    joint_meshes = {}
    for p in parts:
        if p == 3: continue 
        mask = (part_grid == p)
        vox = trimesh.voxel.VoxelGrid(mask, transform=transform)
        # Bounding tool logic using multibox internally
        mesh = trimesh.voxel.ops.multibox(
            centers=vox.sparse_indices.astype(float),
            pitch=1.0, 
            remove_internal_faces=True
        )
        mesh.apply_transform(transform)
        joint_meshes[p] = mesh
        
    for p in parts:
        if p == 3:
            # Cut all joints away from the main body
            final_mesh = original_mesh.copy()
            for jm in joint_meshes.values():
                final_mesh = final_mesh.difference(jm)
        else:
            # Mask the joint back against the original outer boundary
            final_mesh = original_mesh.intersection(joint_meshes[p])
            
        filename = f'{prefix}_part_{p}.obj'
        final_mesh.export(filename)
        print(f" - Saved: {filename}")

if __name__ == "__main__":
    input = "design.obj"
    name = os.path.splitext(input)[0]
    # Lower pitch = higher resolution voxels (takes longer but easier to find a fit)
    mesh, voxel_grid, transform, pitch = voxelize_mesh(input, pitch=0.08)
    
    # Run the stochastic search (up to 2000 trials)
    best_part_grid = explore_interlocking_designs(voxel_grid, max_trials=2000)
    
    # Export if successful
    if best_part_grid is not None:
        export_parts(best_part_grid, transform, name, mesh)