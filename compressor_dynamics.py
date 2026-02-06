import numpy as np

def position_in_safe_set(position, safe_set):
    """
    Check if the given position is in the safe set.

    Args:
        position (tuple): The (x, y) position to check.
        safe_set (np.ndarray): The safe set matrix.

    Returns:
        bool: True if the position is in the safe set, False otherwise.
    """
    x, y = position
    # Check if the position is within the bounds of the safe set
    if x < 0 or y < 0 or x >= safe_set.shape[0] or y >= safe_set.shape[1]:
        return 1
    else:
        return safe_set[x, y] == 1

def position_in_target_set(position, target_set):
    """
    Check if the given position is in the target set.

    Args:
        position (tuple): The (x, y) position to check.
        target_set (np.ndarray): The target set matrix.

    Returns:
        bool: True if the position is in the target set, False otherwise.
    """
    x, y = position
    # Check if the position is within the bounds of the target set
    if x < 0 or y < 0 or x >= target_set.shape[0] or y >= target_set.shape[1]:
        return 0
    else:
        return target_set[x, y] == 1

def compressor_init(com_params, initial_state):
    hypercube_size = com_params['hypercube_size']
    # The first two elements of hypercube size are the scaling of the positions
    hypercube_size_position = hypercube_size[:2]
    # The x and y position are the first two coordinates of the state
    position_continuous = initial_state[:2]
    # Convert continuous position to discrete state
    position = np.floor(position_continuous / hypercube_size_position).astype(int)

    if position_in_target_set(position, com_params['target_set']):
        compressor_state = 2
    elif position_in_safe_set(position, com_params['safe_set']):
        compressor_state = 1
    else:
        compressor_state = 0
    return compressor_state

def compressor_step(com_params, state_trajectory, compressor_state):
    hypercube_size = com_params['hypercube_size']
    # The first two elements of hypercube size are the scaling of the positions
    hypercube_size_position = hypercube_size[:2]

    # If state trajectory is a 2d numpy array, transform to list of vectors
    if isinstance(state_trajectory, np.ndarray) and len(state_trajectory.shape) == 2:
        state_trajectory = [state_trajectory[i, :] for i in range(state_trajectory.shape[0])]

    # The safe set and target set are matrices; rows are discrete x positions, columns y discrete positions.
    # The hypercube size is a vector defining the size of the hypercube in each dimension.
    for state in state_trajectory:
        # The x and y position are the first two coordinates of the state
        position_continuous = state[:2]
        # Convert continuous position to discrete state
        position = np.floor(position_continuous / hypercube_size_position).astype(int)

        # Check if the position is outside the boundaries; if the compressor state is 1, it will be set to 0 if outside.
        if position[0] < 0 or position[1] < 0 or position[0] >= com_params['safe_set'].shape[0] or position[1] >= com_params['safe_set'].shape[1]:
            if compressor_state == 1:
                compressor_state = 0
            continue

        if compressor_state == 2 or (compressor_state == 1 and position_in_target_set(position, com_params['target_set'])):
            compressor_state = 2
        elif compressor_state == 1 and position_in_safe_set(position, com_params['safe_set']) and not position_in_target_set(position, com_params['target_set']):
            compressor_state = 1
        else:
            compressor_state = 0

    return compressor_state