import os


def get_view_paths(root_dir, selected_c=None):
    """
    Get all view-level directory paths in HNU-Gait dataset
    Structure: root_dir/c/id/type/view
    Args:
        root_dir: Root directory of dataset
        selected_c: List of 'c' directories to process (e.g., ['outdoor'])
    Returns:
        List of view directory paths
    """
    view_paths = []
    all_c_dirs = [c for c in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, c))]
    target_c_dirs = all_c_dirs if selected_c is None else [c for c in selected_c if c in all_c_dirs]

    # Warn about missing 'c' directories
    if selected_c:
        missing = [c for c in selected_c if c not in all_c_dirs]
        if missing:
            print(f"Warning: Missing 'c' directories: {missing}")

    # Traverse directory structure
    for c in target_c_dirs:
        c_path = os.path.join(root_dir, c)
        for id_dir in os.listdir(c_path):
            id_path = os.path.join(c_path, id_dir)
            if not os.path.isdir(id_path):
                continue
            for type_dir in os.listdir(id_path):
                type_path = os.path.join(id_path, type_dir)
                if not os.path.isdir(type_path):
                    continue
                for view_dir in os.listdir(type_path):
                    view_path = os.path.join(type_path, view_dir)
                    if os.path.isdir(view_path):
                        view_paths.append(view_path)

    return view_paths


def check_bbox_files(root_dir):
    """Check if bboxes.pkl exists in all view directories"""
    view_paths = get_view_paths(root_dir)
    for view_path in view_paths:
        if not os.path.isfile(os.path.join(view_path, 'bboxes.pkl')):
            print(f"Missing bboxes.pkl: {view_path}")