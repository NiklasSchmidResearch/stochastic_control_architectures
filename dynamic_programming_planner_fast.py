import numpy as np
from parameters import load_parameters
import smpc_gym

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from numba import njit, prange, set_num_threads
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import os
os.environ['OMP_NUM_THREADS'] = '50'
from matplotlib.lines import Line2D
import pickle
#set_num_threads(50) # Set the number of threads for Numba
#set_num_threads(4) # Set the number of threads for Numba

@njit
def convert_state_index_to_xyb_index(state_index: int, safe_set_shape: tuple, hypercube_size: np.ndarray) -> tuple:
    """
    Converts a state index to its corresponding (x, y, b) indices.
    """
    b_index = state_index // (safe_set_shape[1] * safe_set_shape[0])
    x_index = (state_index // safe_set_shape[0]) % safe_set_shape[1]
    y_index = state_index % safe_set_shape[0]

    return x_index, y_index, b_index

@njit
def convert_xyb_to_state_index(x_index: int, y_index: int, b_index: int, safe_set_shape: tuple) -> int:
    """
    Converts (x, y, b) indices to a state index.
    """
    return b_index * (safe_set_shape[1] * safe_set_shape[0]) + x_index * safe_set_shape[0] + y_index

@njit
def convert_continuous_xy_state_to_discrete_xy_index(continuous_state: np.ndarray, hypercube_size: np.ndarray) -> tuple:
    """
    Converts a continuous state (x, y) to discrete indices based on the hypercube size.
    """
    x_index = int(continuous_state[0] / hypercube_size[0])
    y_index = int(continuous_state[1] / hypercube_size[1])

    return x_index, y_index

@njit
def convert_xy_index_to_continuous_xy_position(x_index: int, y_index: int, hypercube_size: np.ndarray) -> np.ndarray:
    """
    Converts discrete x and y indices to continuous positions based on the hypercube size.
    """
    return np.array([x_index * hypercube_size[0], y_index * hypercube_size[1]], dtype=np.float32)

@njit
def position_in_safe_set(position: tuple, safe_set: np.ndarray) -> int:
    """
    Check if the given position is in the safe set.
    Returns 1 if out of bounds (as per original function's logic), or safe_set[x,y] == 1 if in bounds.
    """
    x, y = position
    # Check if the position is within the bounds of the safe set
    if x < 0 or y < 0 or x >= safe_set.shape[0] or y >= safe_set.shape[1]:
        return 0
    else:
        return safe_set[x, y] == 1

@njit
def position_in_target_set(position: tuple, target_set: np.ndarray) -> int:
    """
    Check if the given position is in the target set.
    Returns 0 if out of bounds (as per original function's logic), or target_set[x,y] == 1 if in bounds.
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

@njit
def compressor_step(hypercube_size_com: np.ndarray, safe_set_com: np.ndarray, target_set_com: np.ndarray, state_trajectory: np.ndarray, compressor_state: int) -> int:
    """
    Optimized version of compressor_step using Numba for JIT compilation.
    This function processes a state trajectory and updates the compressor state.
    It assumes 'state_trajectory' is a 2D NumPy array (N, 2) where N is the number of points.
    """
    hypercube_size_position = hypercube_size_com[:2]
    safe_set_shape_x = safe_set_com.shape[0]
    safe_set_shape_y = safe_set_com.shape[1]

    # Iterate through each point in the state_trajectory
    for i in range(state_trajectory.shape[0]):
        position_continuous = state_trajectory[i, :2]
        x_pos, y_pos = convert_continuous_xy_state_to_discrete_xy_index(position_continuous, hypercube_size_position)

        # Explicit boundary check as in original compressor_step
        if x_pos < 0 or y_pos < 0 or x_pos >= safe_set_shape_x or y_pos >= safe_set_shape_y:
            if compressor_state == 1:
                compressor_state = 0
            continue # Skip to the next point in the trajectory

        # Now, apply the compressor state logic using the helper functions for in-bounds positions
        # Note: The helper functions return int (0 or 1), which Numba can use in boolean contexts.
        in_target = position_in_target_set((x_pos, y_pos), target_set_com)
        in_safe = position_in_safe_set((x_pos, y_pos), safe_set_com)

        if compressor_state == 2 or (compressor_state == 1 and in_target):
            compressor_state = 2
        elif compressor_state == 1 and in_safe and not in_target:
            compressor_state = 1
        else:
            compressor_state = 0

    return compressor_state

# --- Optimized main dynamic programming function ---
@njit(parallel=True) # Enable parallelization for the state_index loop [2]
def optimized_dp_calculation_single_state_k(
    N_dp: int, state_dim: int, safe_set_shape: tuple, hypercube_size_dp: np.ndarray, r_underline: np.ndarray,
    transition_kernel_single_state: np.ndarray, samples_for_each_state_action_pair: int,
    cost_function_k: np.ndarray, value_function_k: np.ndarray, value_function_k_plus_one: np.ndarray, optimal_policy_k: np.ndarray, action_dim: int,
    com_params_hypercube_size: np.ndarray, com_params_safe_set: np.ndarray, com_params_target_set: np.ndarray, k: int, robustification: bool
) -> tuple:
    """
    Optimized dynamic programming function using Numba for JIT compilation and parallelization.
    All necessary 'self' attributes are passed as explicit arguments to ensure Numba compatibility.
    """
    # Numba will optimize these nested loops and array operations significantly.
    # tqdm.write(f"Time-step {k}") # Removed: Numba does not optimize I/O operations.
                                # If you need progress, wrap the call to this function
                                # in a Python-level tqdm loop.

    # Use prange for parallelization over state_index.
    # Numba will automatically distribute these independent computations across threads. [2]
    for state_index in prange(state_dim):
        # Convert state index to discrete x, y, b indices
        x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index,
                                                                     safe_set_shape,
                                                                     hypercube_size_dp)

        # Transform discrete xy state index to continuous state
        xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, hypercube_size_dp)

        # Concatenate x and y to form the continuous system state
        system_state = np.concatenate((xy_pos, r_underline)) #[3, 4]

        best_action = 0
        best_value = -np.inf  # Initialize best value to negative infinity using NumPy's inf
        #print("sample_index", state_index, "b_index", b_index)

        for action in range(action_dim):
            empirical_value_of_state_action_pair = 0.0

            # This loop is also optimized by Numba
            for sample_index in range(samples_for_each_state_action_pair):
                # Extract and shift trajectory data (vectorized NumPy operations)
                x_data_shifted = transition_kernel_single_state[sample_index, action, 0, :] + xy_pos[0]
                y_data_shifted = transition_kernel_single_state[sample_index, action, 1, :] + xy_pos[1]

                # Compute the compressor state for the new trajectory using the optimized function
                next_b_index = compressor_step(
                    com_params_hypercube_size,
                    com_params_safe_set,
                    com_params_target_set,
                    np.column_stack((x_data_shifted, y_data_shifted)), # Ensure 2D array for compressor_step
                    b_index
                )

                # Convert the next state back to a discrete index
                next_x_index, next_y_index = convert_continuous_xy_state_to_discrete_xy_index(
                    np.array([x_data_shifted[-1], y_data_shifted[-1]]), hypercube_size_dp)

                # Use np.clip for robust boundary handling, ensuring indices are within bounds
                # b_idx_next is already computed with respect to the boundaries in compressor_step
                if next_x_index < 0:
                    next_x_index = 0
                elif next_x_index > safe_set_shape[0] - 1:
                    next_x_index = safe_set_shape[0] - 1
                if next_y_index < 0:
                    next_y_index = 0
                elif next_y_index > safe_set_shape[1] - 1:
                    next_y_index = safe_set_shape[1] - 1

                next_state_index = convert_xyb_to_state_index(next_x_index, next_y_index, next_b_index,
                                                              safe_set_shape)
                if robustification:
                    # For every neighboring pixel within bounds, check if the value_function_k_plus_one[next_state_index] is smaller and take the smallest one.
                    min_value_of_neighbors = 2
                    worst_neighbor = next_state_index
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            next_x_index_neighbor = next_x_index + dx
                            next_y_index_neighbor = next_y_index + dy

                            # Ensure indices are within bounds
                            if 0 <= next_x_index_neighbor < safe_set_shape[0] and 0 <= next_y_index_neighbor < safe_set_shape[1]:
                                # # If neighbor is outside the safe set and target set, set b_index_next_neighbor to 0
                                # if not position_in_safe_set((next_x_index_neighbor, next_y_index_neighbor), com_params_safe_set) \
                                #         and not position_in_target_set((next_x_index_neighbor, next_y_index_neighbor), com_params_target_set) and b_index<2:
                                #     next_b_index_neighbor = 0
                                # else:
                                next_b_index_neighbor = next_b_index

                                # Convert to state index
                                next_state_index_neighbor = convert_xyb_to_state_index(
                                    next_x_index_neighbor, next_y_index_neighbor, next_b_index_neighbor, safe_set_shape)

                                if value_function_k_plus_one[next_state_index_neighbor] < min_value_of_neighbors:
                                    min_value_of_neighbors = value_function_k_plus_one[next_state_index_neighbor]
                                    worst_neighbor = next_state_index_neighbor
                            else:
                                if b_index <2:
                                    min_value_of_neighbors = 0
                    next_state_index = worst_neighbor
                # Compute the value for this action
                if min_value_of_neighbors == 0: # Catches the case that the worst neighbor is outside the region
                    # TODO MAKE THIS CLEANER BUT FINDING THE MIN VALUE RATHER THAN OVERWRITING NEXT_STATE_INDEX
                    value = cost_function_k[state_index, action, k]
                else:
                    value = cost_function_k[state_index, action, k] + value_function_k_plus_one[next_state_index]
                if b_index == 2 and min_value_of_neighbors==0:
                    print("This should never happen. k: ", k, " \nstate_index: ", state_index, " \naction: ", action, " \nnext_state_index: ", next_state_index, " \nvalue: ", value, "\n\n")

                empirical_value_of_state_action_pair += value

            # Average the empirical value
            empirical_value_of_state_action_pair /= samples_for_each_state_action_pair

            # Update the best action if the empirical value is better
            if empirical_value_of_state_action_pair > best_value:
                best_value = empirical_value_of_state_action_pair
                best_action = action

        # Update the value function and optimal policy
        value_function_k[state_index] = best_value
        optimal_policy_k[state_index] = best_action

    return value_function_k, optimal_policy_k # Return the updated arrays


# --- Optimized main dynamic programming function ---
@njit(parallel=True) # Enable parallelization for the state_index loop [2]
def optimized_dp_calculation_single_state_k_jcc(
    N_dp: int, state_dim: int, safe_set_shape: tuple, hypercube_size_dp: np.ndarray, r_underline: np.ndarray,
    transition_kernel_single_state: np.ndarray, samples_for_each_state_action_pair: int,
    cost_function_k: np.ndarray, value_function_k: np.ndarray, value_function_k_safety: np.ndarray, value_function_k_cost: np.ndarray, value_function_k_plus_one: np.ndarray, value_function_k_plus_one_safety: np.ndarray, value_function_k_plus_one_cost: np.ndarray, optimal_policy_k: np.ndarray, action_dim: int,
    com_params_hypercube_size: np.ndarray, com_params_safe_set: np.ndarray, com_params_target_set: np.ndarray, k: int, robustification: bool
) -> tuple:
    """
    Optimized dynamic programming function using Numba for JIT compilation and parallelization.
    All necessary 'self' attributes are passed as explicit arguments to ensure Numba compatibility.
    """
    # Numba will optimize these nested loops and array operations significantly.
    # tqdm.write(f"Time-step {k}") # Removed: Numba does not optimize I/O operations.
                                # If you need progress, wrap the call to this function
                                # in a Python-level tqdm loop.

    # Use prange for parallelization over state_index.
    # Numba will automatically distribute these independent computations across threads. [2]
    for state_index in prange(state_dim):
        # Convert state index to discrete x, y, b indices
        x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index,
                                                                     safe_set_shape,
                                                                     hypercube_size_dp)

        # Transform discrete xy state index to continuous state
        xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, hypercube_size_dp)

        # Concatenate x and y to form the continuous system state
        system_state = np.concatenate((xy_pos, r_underline)) #[3, 4]

        best_action = 0
        best_value = -np.inf  # Initialize best value to negative infinity using NumPy's inf
        #print("sample_index", state_index, "b_index", b_index)

        for action in range(action_dim):
            empirical_value_of_state_action_pair = 0.0
            empirical_value_of_state_action_pair_safety = 0.0
            empirical_value_of_state_action_pair_cost = 0.0

            # This loop is also optimized by Numba
            for sample_index in range(samples_for_each_state_action_pair):
                # Extract and shift trajectory data (vectorized NumPy operations)
                x_data_shifted = transition_kernel_single_state[sample_index, action, 0, :] + xy_pos[0]
                y_data_shifted = transition_kernel_single_state[sample_index, action, 1, :] + xy_pos[1]

                # Compute the compressor state for the new trajectory using the optimized function
                next_b_index = compressor_step(
                    com_params_hypercube_size,
                    com_params_safe_set,
                    com_params_target_set,
                    np.column_stack((x_data_shifted, y_data_shifted)), # Ensure 2D array for compressor_step
                    b_index
                )

                # Convert the next state back to a discrete index
                next_x_index, next_y_index = convert_continuous_xy_state_to_discrete_xy_index(
                    np.array([x_data_shifted[-1], y_data_shifted[-1]]), hypercube_size_dp)

                # Use np.clip for robust boundary handling, ensuring indices are within bounds
                # b_idx_next is already computed with respect to the boundaries in compressor_step
                if next_x_index < 0:
                    next_x_index = 0
                elif next_x_index > safe_set_shape[0] - 1:
                    next_x_index = safe_set_shape[0] - 1
                if next_y_index < 0:
                    next_y_index = 0
                elif next_y_index > safe_set_shape[1] - 1:
                    next_y_index = safe_set_shape[1] - 1

                next_state_index = convert_xyb_to_state_index(next_x_index, next_y_index, next_b_index,
                                                              safe_set_shape)

                value = cost_function_k[state_index, action, k] + value_function_k_plus_one[next_state_index]
                value_safety = value_function_k_plus_one_safety[next_state_index]   # Safety appears only in terminal cost
                value_cost = cost_function_k[state_index, action, k] + value_function_k_plus_one_cost[next_state_index] # cost does not appear in terminal cost but stage cost

                empirical_value_of_state_action_pair += value
                empirical_value_of_state_action_pair_safety += value_safety
                empirical_value_of_state_action_pair_cost += value_cost

            # Average the empirical value
            empirical_value_of_state_action_pair /= samples_for_each_state_action_pair
            empirical_value_of_state_action_pair_safety /= samples_for_each_state_action_pair
            empirical_value_of_state_action_pair_cost /= samples_for_each_state_action_pair

            # Update the best action if the empirical value is better
            if empirical_value_of_state_action_pair > best_value:
                best_value = empirical_value_of_state_action_pair
                best_value_safety = empirical_value_of_state_action_pair_safety
                best_value_cost = empirical_value_of_state_action_pair_cost
                best_action = action

        # Update the value function and optimal policy
        value_function_k[state_index] = best_value
        value_function_k_safety[state_index] = best_value_safety
        value_function_k_cost[state_index] = best_value_cost
        optimal_policy_k[state_index] = best_action

    return value_function_k, value_function_k_safety, value_function_k_cost, optimal_policy_k # Return the updated arrays

def remove_one_pixel_boundary(image_matrix):
    """
    Eliminates a one-pixel wide boundary of '1's in a binary (0s and 1s) NumPy matrix,
    setting them to '0'. This effectively "erodes" the outer layer of the '1' regions.

    Args:
        image_matrix (np.ndarray): A 2D NumPy array representing a black and white
                                   picture, where '1's are white pixels and '0's
                                   are black pixels.

    Returns:
        np.ndarray: A new NumPy array with the one-pixel boundary of '1's removed.
    """
    if not isinstance(image_matrix, np.ndarray) or image_matrix.ndim != 2:
        print("Error: Input must be a 2D NumPy array.")
        return image_matrix

    rows, cols = image_matrix.shape
    # Create a copy of the original matrix to store the modified image.
    # This prevents modifying the array while iterating over it, which could
    # lead to incorrect results.
    modified_matrix = image_matrix.copy()

    # Iterate through each pixel. We need to check neighbors, so we avoid the
    # very outer boundary to simplify neighbor checking logic.
    for r in range(rows):
        for c in range(cols):
            # If the current pixel is a '1'
            if image_matrix[r, c] == 1:
                is_boundary = False

                # Check if it's on the absolute border of the image
                if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                    is_boundary = True
                else:
                    # Check the 8 surrounding neighbors (including diagonals)
                    # We iterate through a 3x3 window around the current pixel [r, c]
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0:
                                continue # Skip the current pixel itself

                            neighbor_r, neighbor_c = r + dr, c + dc

                            # Check if the neighbor is within bounds
                            # (though for inner loop, it usually will be due to outer loop range)
                            if 0 <= neighbor_r < rows and 0 <= neighbor_c < cols:
                                if image_matrix[neighbor_r, neighbor_c] == 0:
                                    is_boundary = True
                                    break # Found a '0' neighbor, it's a boundary pixel
                        if is_boundary:
                            break # No need to check further neighbors for this pixel

                if is_boundary:
                    modified_matrix[r, c] = 0 # Set boundary '1' to '0'

    return modified_matrix


class DynamicProgrammingPlanner:
    def __init__(self, seed: int = 42, initial_system_state : np.ndarray = np.zeros((12,), dtype=np.float32), COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY=False):
        self.seed = seed
        self.COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY = COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY
        self.com_params, self.dp_params, self.mpc_params, self.sim_params = load_parameters()

        if self.dp_params['robustification'] == True:
            self.robustify_safe_and_target_set(verbose = False)

        self.system_state = initial_system_state
        self.compressor_state = None

        # The transition kernel maps from the current state and action to a distribution over next states. It is therefore a three-dimensional matrix.
        self.state_dim_x = self.com_params['safe_set'].shape[0]
        self.state_dim_y = self.com_params['safe_set'].shape[1]
        self.state_dim_b = 3
        self.state_dim = self.state_dim_x * self.state_dim_y * self.state_dim_b
        self.action_dim = self.dp_params['M_a']

        # The hypercube size denotes the size of each pixel of the safe and unsafe map loaded by the compressor.
        self.hypercube_size = self.com_params['hypercube_size']
        if COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY:
            self.transition_kernel_single_state = np.zeros((self.dp_params['samples_for_each_state_action_pair'],        # Number of samples for each state-action pair
                                               self.action_dim,                                                         # Number of actions
                                               2,                                                                       # Number of dimensions in the state (x, y)
                                               self.mpc_params['J']*self.sim_params['simulation_steps_per_input']+1,  # Number of states in the trajectory J * simulation steps + 1 (+1 because of initial state)
                                               ))
        else:
            self.transition_kernel = np.zeros((self.state_dim, self.action_dim, self.state_dim))

        self.smpc_loop = smpc_gym.MPCEnv(seed=self.seed, initial_system_state=self.system_state)


        # Define cost function as a matrix.
        self.cost_function_k = np.zeros((self.state_dim, self.action_dim, self.dp_params['N']))  # Initialize cost function as a 3D matrix
        self.cost_function_N = np.zeros((self.state_dim))  # Initialize terminal cost function as a matrix


        self.value_function = np.zeros((self.state_dim, self.dp_params['N'] + 1))  # Initialize value function as a 2D matrix
        self.optimal_policy = np.zeros((self.state_dim, self.dp_params['N']), dtype=int)  # Initialize optimal policy as a 2D matrix

        # TODO:
        #  4. Implement a function that computes an optimal policy
        #  2. Define cost function as a matrix.
        #  4. Implement a function that computes an optimal JCC policy

    def load_kernel(self):
        """
        Loads the transition kernel from a file.
        """
        try:
            if self.COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY:
                self.transition_kernel_single_state = np.load('transition_kernel_single_state.npy')
                self.smpc_loop.command_list = np.load('mpc_command_list_single_state.npy', allow_pickle=True)
                print("Single step transition kernel loaded successfully.")
            else:
                # Load the full transition kernel
                self.transition_kernel = np.load('transition_kernel.npy')
                self.smpc_loop.command_list = np.load('mpc_command_list.npy', allow_pickle=True)
                print("Transition kernel loaded successfully.")
        except FileNotFoundError:
            print("Transition kernel file not found. Please compute the kernel first.")

    def compute_kernel(self):
        if self.COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY:
            print("Computing kernel for a single state only. Kernel computation will be fast and more scalable, but executing the DP algorithm will take longer compared to when the full kernel is computed.")
            #self.compute_kernel_single_state()
            print("Running Multithreading with 50 cores")
            self.compute_kernel_multithreaded(max_workers=50)
        else:
            print("Computing kernel exploiting translation invariance. This may take a while.")
            self.compute_kernel_exploiting_translation_invariance()

    def robustify_safe_and_target_set(self, verbose=False):
        print('Shrinking the safe and target set for compressor robustification')
        safe_set = self.com_params['safe_set'].copy()
        target_set = self.com_params['target_set'].copy()
        # First remove a one pixel boundary from the target set
        target_set_reduced = remove_one_pixel_boundary(target_set)
        # Add the removed boundary to the safe set instead
        safe_and_target_set = safe_set + target_set
        # Now remove a one pixel boundary from the safe set
        safe_and_target_set_reduced = remove_one_pixel_boundary(safe_and_target_set)
        safe_set_reduced = safe_and_target_set_reduced - target_set_reduced

        self.com_params['safe_set_tightened'] = safe_set_reduced
        self.com_params['target_set_tightened'] = target_set_reduced

        if verbose:
            plt.figure(123)
            # Define image extent with y-axis increasing upwards
            x_extent = self.com_params['safe_set'].shape[1] * self.com_params['hypercube_size'][0]
            y_extent = self.com_params['safe_set'].shape[0] * self.com_params['hypercube_size'][1]

            # Plot the safe and target sets with corrected extent
            plt.imshow(self.com_params['safe_set'], cmap='Greens', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
            plt.imshow(self.com_params['safe_set_tightened'], cmap='Blues', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
            plt.imshow(self.com_params['target_set'], cmap='Reds', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
            plt.imshow(self.com_params['target_set_tightened'], cmap='Oranges', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
            ax = plt.gca()
            ax.set_xticks(np.arange(0, x_extent, self.com_params['hypercube_size'][0] * 10))
            ax.set_yticks(np.arange(0, y_extent, self.com_params['hypercube_size'][1] * 10))
            ax.set_xticks(np.arange(0, x_extent, self.com_params['hypercube_size'][0]), minor=True)
            ax.set_yticks(np.arange(0, y_extent, self.com_params['hypercube_size'][1]), minor=True)

            # Draw the major grid lines
            plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)

            # Draw the minor grid lines
            plt.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)

            # No need to invert the axis now
            plt.gca().invert_yaxis()
            plt.show()

    def compute_kernel_for_action(self, action):
        """
        Computes the kernel for a single action.
        This function will be run by a worker thread.
        """
        local_kernel_data = np.zeros(
            (self.dp_params['samples_for_each_state_action_pair'], 2, self.mpc_params['J']*self.sim_params['simulation_steps_per_input']+1))

        for sample_index in range(self.dp_params['samples_for_each_state_action_pair']):
            state_index = 0
            x_index, y_index, _ = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape,
                                                                   self.hypercube_size)
            xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)
            system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))

            # The smpc_loop object might not be thread-safe; you might need to create a new one for each thread
            self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=0)
            next_state, reward, done, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(
                action, RETURN_DEBUG_INFORMATION=True)

            step_trajectory_as_array = np.transpose(np.array(step_trajectory))
            step_trajectory_xy = step_trajectory_as_array[0:2, :]

            local_kernel_data[sample_index, :, :] = step_trajectory_xy

        return action, local_kernel_data

    def compute_kernel_multithreaded(self, max_workers=50):
        """
        Computes the kernel using a thread pool with a fixed number of workers.
        """
        num_actions = self.action_dim

        # Initialize the shared transition kernel
        self.transition_kernel_single_state = np.zeros((self.dp_params['samples_for_each_state_action_pair'],
                                                        num_actions, 2,
                                                        self.mpc_params['J']*self.sim_params['simulation_steps_per_input']+1))

        # Use ThreadPoolExecutor to manage a pool of threads
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # executor.map automatically handles the distribution and queuing of tasks
            results = list(tqdm(executor.map(self.compute_kernel_for_action, range(num_actions)), total=num_actions))

        # Recombine results from all threads
        for action, kernel_data in results:
            self.transition_kernel_single_state[:, action, :, :] = kernel_data

        np.save('transition_kernel_single_state.npy', self.transition_kernel_single_state)
        np.save('mpc_command_list_single_state.npy', self.smpc_loop.command_list)
        print("Single state transition kernel and mpc command list computed and saved successfully.")

    def compute_kernel_single_state(self):
        """
        Computes the kernel for the dynamic programming planner from a single state only. Translation invariance may be used to generalize to other states.
        """
        # Go over all states and actions and compute the transition probabilities to next states
        for action in tqdm(range(self.action_dim)):
            for sample_index in range(self.dp_params['samples_for_each_state_action_pair']):
                # Exploit translation invariance by always starting from the same state
                state_index = 0
                # From the state index, compute the discrete x, y and b.
                x_index, y_index, _ = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape, self.hypercube_size)
                # Transform discrete xy state index to continuous state
                xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)
                # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))
                # Set the system state in the MPC environment
                self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=0)
                # Sample next state based on the current state and action
                next_state, reward, done, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(action, RETURN_DEBUG_INFORMATION=True)

                step_trajectory_as_array = np.transpose(np.array(step_trajectory))
                step_trajectory_xy = step_trajectory_as_array[0:2, :]

                # Update the transition kernel with the sampled next state
                self.transition_kernel_single_state[sample_index, action, :, :] = step_trajectory_xy
        # Save kernel in file "transition_kernel.npy"
        np.save('transition_kernel_single_state.npy', self.transition_kernel_single_state)
        np.save('mpc_command_list_single_state.npy', self.smpc_loop.command_list)
        print("Single state transition kernel and mpc command list computed and saved successfully.")

    def compute_kernel_exploiting_translation_invariance(self):
        """
        Computes the kernel for the dynamic programming planner.
        """
        # Go over all states and actions and compute the transition probabilities to next states
        for action in tqdm(range(self.action_dim)):
            for _ in range(self.dp_params['samples_for_each_state_action_pair']):
                # Exploit translation invariance by always starting from the same state
                state_index = 0

                # From the state index, compute the discrete x, y and b.
                x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape, self.hypercube_size)
                # Transform discrete xy state index to continuous state
                xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)
                # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))
                # Set the system state in the MPC environment
                self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=b_index)
                # Sample next state based on the current state and action
                next_state, reward, done, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(action, RETURN_DEBUG_INFORMATION=True)

                step_trajectory_as_array = np.transpose(np.array(step_trajectory))
                step_trajectory_xy = step_trajectory_as_array[0:2, :]

                # step_trajectory can now be shifted to the respective initial states.
                for state_index_2 in range(self.state_dim):
                    x_index_2, y_index_2, b_index_2 = convert_state_index_to_xyb_index(state_index_2, self.com_params['safe_set'].shape, self.hypercube_size)
                    xy_pos_2 = convert_xy_index_to_continuous_xy_position(x_index_2, y_index_2, self.hypercube_size)
                    shift = xy_pos_2 - xy_pos
                    step_trajectory_xy_2 = step_trajectory_xy + np.reshape(shift, (2,1))
                    # Compute compressor state for the new trajectory using the compressor-step function
                    next_b_index_2 = compressor_step(self.com_params, step_trajectory_xy_2, b_index_2)

                    # Convert the next state back to a discrete index
                    next_state_2 = step_trajectory_xy_2[:, -1]
                    next_x_index_2, next_y_index_2 = convert_continuous_xy_state_to_discrete_xy_index(next_state_2, self.hypercube_size)
                    # If indices out of bounds, interpolate to closest pixel
                    if next_x_index_2 < 0:
                        next_x_index_2 = 0
                    elif next_x_index_2 >= self.com_params['safe_set'].shape[1]:
                        next_x_index_2 = self.com_params['safe_set'].shape[1] - 1
                    if next_y_index_2 < 0:
                        next_y_index_2 = 0
                    elif next_y_index_2 >= self.com_params['safe_set'].shape[0]:
                        next_y_index_2 = self.com_params['safe_set'].shape[0] - 1

                    next_state_index_2 = convert_xyb_to_state_index(next_x_index_2, next_y_index_2, next_b_index_2, self.com_params['safe_set'].shape)

                    # Update the transition kernel with the sampled next state
                    self.transition_kernel[state_index_2, action, next_state_index_2] += 1/self.dp_params['samples_for_each_state_action_pair']
        # Save kernel in file "transition_kernel.npy"
        np.save('transition_kernel.npy', self.transition_kernel)
        np.save('mpc_command_list.npy', self.smpc_loop.command_list)

    def compute_kernel_without_translation_invariance(self):
        """
        Not validated! It takes too long to compute the kernel without exploiting translation invariance.
        """
        # Go over all states and actions and compute the transition probabilities to next states
        for state_index in tqdm(range(self.state_dim)):
            for action in range(self.action_dim):
                for _ in range(self.dp_params['samples_for_each_state_action_pair']):
                    # From the state index, compute the discrete x, y and b.
                    x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape, self.hypercube_size)

                    # Transform discrete xy state index to continuous state
                    xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)

                    # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                    system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))

                    # Set the system state in the MPC environment
                    self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=b_index)

                    # Sample next state based on the current state and action
                    next_state, reward, done, truncated, info = self.smpc_loop.step(action)
                    # Convert the next state back to a discrete index
                    next_b_index = next_state['b']
                    next_x_index, next_y_index = convert_continuous_xy_state_to_discrete_xy_index(next_state['x_upper'], self.hypercube_size)
                    next_state_index = convert_xyb_to_state_index(next_x_index, next_y_index, next_b_index, self.com_params['safe_set'].shape)

                    # Update the transition kernel with the sampled next state
                    self.transition_kernel[state_index, action, next_state_index] += 1/self.dp_params['samples_for_each_state_action_pair']
        # Save kernel in file "transition_kernel.npy"
        np.save('transition_kernel.npy', self.transition_kernel)

    def test_transition_kernel_computation(self):
        if self.COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY:
            self.test_transition_kernel_computation_single_state()
        else:
            print("Testing the transition kernel computation for non-single state kernel is not tested.")
            self.test_transition_kernel_computation()

    def test_transition_kernel_computation_single_state(self):
        # Plot a few trajectories generated for some command and compare this to the distribution of the transition kernel.
        for state_index in [48, 0, 242]:#, 100, 300

            fig = plt.figure(state_index)
            for action in tqdm([0,1,2]):

                plt.subplot(311 + action)

                # From the state index, compute the discrete x, y and b.
                x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape,
                                                                             self.hypercube_size)

                # Transform discrete xy state index to continuous state
                xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)

                # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))

                for sample_index in range(self.dp_params['samples_for_each_state_action_pair']):
                    # Set the system state in the MPC environment
                    self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=self.compressor_state)
                    # Sample next state based on the current state and action
                    next_state, reward, terminated, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(action, RETURN_DEBUG_INFORMATION = True)
                    step_trajectory_as_array = np.transpose(np.array(step_trajectory))
                    # Extract the trajectory from the transition kernel for the given action
                    x_data_shifted = self.transition_kernel_single_state[sample_index, action, 0, :] + xy_pos[0]
                    y_data_shifted = self.transition_kernel_single_state[sample_index, action, 1, :] + xy_pos[1]

                    x_data = step_trajectory_as_array[0, :]
                    y_data = step_trajectory_as_array[1, :]

                    plt.plot(x_data, y_data, color='g', label=[
                        'Quadcopter Trajectory; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                            q_x) + ', qy=' + str(q_y)])
                    plt.plot(x_data_shifted, y_data_shifted, color='b', label=[
                        'Quadcopter Trajectory; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                            q_x) + ', qy=' + str(q_y)])
                step_trajectory_as_array = np.transpose(np.array(step_trajectory))
                x_ref = reference[0,:]
                y_ref = reference[1,:]
                plt.plot(x_ref, y_ref, color='r', label=[
                    'Quadcopter Reference; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                        q_x) + ', qy=' + str(q_y)], linestyle='--')

                plt.xlabel('X Position (m)')
                plt.ylabel('Y Position (m)')
                plt.grid(True)

                plt.title('DP Modul Kernel Tester. Green: Newly generated trajectories from state. Blue: Stored trajectories from the transition kernel. Red: Reference trajectory.' + ', a_idx=' + str(action) + ', qx=' + str(
                        q_x) + ', qy=' + str(q_y))
        plt.show(block=False)

    def test_transition_kernel_computation(self):
        # FUNCTION NOT TESTES AND VALIDATED!


        # Plot a few trajectories generated for some command and compare this to the distribution of the transition kernel.
        for state_index in [0, 100, 300]:
            for action in [0,1,2]:

                fig = plt.figure(state_index + action)
                plt.subplot(111)
                for _ in range(self.dp_params['samples_for_each_state_action_pair']):
                    # From the state index, compute the discrete x, y and b.
                    x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index, self.com_params['safe_set'].shape,
                                                                                 self.hypercube_size)

                    # Transform discrete xy state index to continuous state
                    xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)

                    # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                    system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))

                    # Set the system state in the MPC environment
                    self.smpc_loop.reset(initial_system_state=system_state, initial_compressor_state=self.b_index)

                    # Sample next state based on the current state and action
                    next_state, reward, terminated, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(action, RETURN_DEBUG_INFORMATION = True)
                    step_trajectory_as_array = np.transpose(np.array(step_trajectory))
                    x_data = step_trajectory_as_array[0, :]
                    y_data = step_trajectory_as_array[1, :]
                    x_ref = reference[0,:]
                    y_ref = reference[1,:]

                    plt.plot(x_data, y_data, color='b', label=[
                        'Quadcopter Trajectory; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                            q_x) + ', qy=' + str(q_y)])
                    plt.plot(x_ref, y_ref, color='b', label=[
                        'Quadcopter Reference; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                            q_x) + ', qy=' + str(q_y)], linestyle='--')

        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('Quadcopter Trajectory')
        plt.legend()
        plt.grid(True)
        plt.show(block=False)

    def set_cost_function_to_jcc_min_time_reach_avoidance(self, kappa):
        # Set the cost function to a maximum reach avoidance cost function.
        # Therefore, it always has zero cost under all state-action pairs, expect for terminal time where it is one when the compressor state is two.
        # The compressor state is b_index = state_index // (safe_set_shape[1] * safe_set_shape[0])
        self.cost_function_k = np.zeros((self.state_dim, self.action_dim, self.dp_params['N']))  # Initialize cost function as a 3D matrix
        # Instead of min_time, we set a cost that incentives the system to stay close to the center via a linear distance penalty.
        # First define a matrix of the size of the map that contains all costs
        distance_matrix = np.zeros((self.state_dim_x, self.state_dim_y))
        center_x = self.state_dim_x / 2
        center_y = self.state_dim_y / 2
        for x_idx in range(self.state_dim_x):
            for y_idx in range(self.state_dim_y):
                distance_matrix[x_idx, y_idx] = np.sqrt((x_idx - center_x) ** 2 + (y_idx - center_y) ** 2)
        # Normalize the distance matrix to have values between 0 and 1
        max_distance = np.max(distance_matrix)
        distance_matrix /= max_distance
        # Put a weigth based on duration of DP step
        #   distance_matrix *= self.mpc_params['delta_t']*self.mpc_params['J']
        #   Currently just putting dt cost; better to compute ct cost
        # Now assign the distance-based costs to the cost function for all states
        for state_index in range(self.state_dim):
            x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index,
                                                                         self.com_params['safe_set'].shape,
                                                                         self.hypercube_size)
            # Negative reward of distance to center implies that the DP will try to minimize distance to center
            if b_index == 1:
                self.cost_function_k[state_index, :, :] = -distance_matrix[x_index, y_index]

        self.cost_function_N = np.zeros((self.state_dim))  # Initialize terminal cost function as a matrix
        self.cost_function_N[self.state_dim_x * self.state_dim_y * 2:] = kappa  # Set terminal cost to 1 for all states with compressor state 2 (b_index = 2)

    def set_cost_function_to_max_reach_avoidance(self):
        # Set the cost function to a maximum reach avoidance cost function.
        # Therefore, it always has zero cost under all state-action pairs, expect for terminal time where it is one when the compressor state is two.
        # The compressor state is b_index = state_index // (safe_set_shape[1] * safe_set_shape[0])
        self.cost_function_k = np.zeros((self.state_dim, self.action_dim, self.dp_params['N']))  # Initialize cost function as a 3D matrix
        self.cost_function_N = np.zeros((self.state_dim))  # Initialize terminal cost function as a matrix
        self.cost_function_N[self.state_dim_x * self.state_dim_y * 2:] = 1  # Set terminal cost to 1 for all states with compressor state 2 (b_index = 2)

    def set_cost_function_to_max_avoidance(self):
        # Set the cost function to a maximum reach avoidance cost function.
        # Therefore, it always has zero cost under all state-action pairs, expect for terminal time where it is one when the compressor state is two.
        # The compressor state is b_index = state_index // (safe_set_shape[1] * safe_set_shape[0])
        self.cost_function_k = np.zeros((self.state_dim, self.action_dim, self.dp_params['N']))  # Initialize cost function as a 3D matrix
        self.cost_function_N = np.zeros((self.state_dim))  # Initialize terminal cost function as a matrix
        self.cost_function_N[self.state_dim_x * self.state_dim_y:] = 1  # Set terminal cost to 1 for all states with compressor state 2 (b_index = 2)

    def run_dp_recursion_single_state(self):
        self.value_function = np.zeros((self.state_dim, self.dp_params['N'] + 1))  # Initialize value function as a 2D matrix
        self.optimal_policy = np.zeros((self.state_dim, self.dp_params['N']), dtype=int)  # Initialize optimal policy as a 2D matrix
        # Set the terminal value function to the cost function at time N
        self.value_function[:, -1] = self.cost_function_N

        # Run the DP recursion backwards in time
        print('Running DP recursion backwards in time...')
        for k in range(self.dp_params['N'] - 1, -1, -1):
            tqdm.write(f"Time-step {k}")
            for state_index in tqdm(range(self.state_dim)):
                # From the state index, compute the discrete x, y and b.
                x_index, y_index, b_index = convert_state_index_to_xyb_index(state_index,
                                                                             self.com_params['safe_set'].shape,
                                                                             self.hypercube_size)

                # Transform discrete xy state index to continuous state
                xy_pos = convert_xy_index_to_continuous_xy_position(x_index, y_index, self.hypercube_size)

                # concatenate x and y to form the continuous state with self.mpc_params['r_underline']
                system_state = np.concatenate((xy_pos, self.mpc_params['r_underline']))

                best_action = 0
                best_value = float('-inf')  # Initialize best value to negative infinity
                for action in range(self.action_dim):
                    empirical_value_of_state_action_pair = 0.0
                    for sample_index in range(self.dp_params['samples_for_each_state_action_pair']):
                        # Extract the trajectory from the transition kernel for the given action
                        x_data_shifted = self.transition_kernel_single_state[sample_index, action, 0, :] + xy_pos[0]
                        y_data_shifted = self.transition_kernel_single_state[sample_index, action, 1, :] + xy_pos[1]
                        # Compute the compressor state for the new trajectory using the compressor-step function
                        #hypercube_size_com: np.ndarray, safe_set_com: np.ndarray, target_set_com: np.ndarray, state_trajectory: np.ndarray, compressor_state
                        next_b_index = compressor_step(self.com_params, np.array([x_data_shifted, y_data_shifted]).T, b_index)
                        # Convert the next state back to a discrete index
                        next_x_index, next_y_index = convert_continuous_xy_state_to_discrete_xy_index(
                            np.array([x_data_shifted[-1], y_data_shifted[-1]]), self.hypercube_size)
                        # If indices out of bounds, interpolate to closest pixel
                        if next_x_index < 0:
                            next_x_index = 0
                        elif next_x_index >= self.com_params['safe_set'].shape[1]:
                            next_x_index = self.com_params['safe_set'].shape[1] - 1
                        if next_y_index < 0:
                            next_y_index = 0
                        elif next_y_index >= self.com_params['safe_set'].shape[0]:
                            next_y_index = self.com_params['safe_set'].shape[0] - 1
                        next_state_index = convert_xyb_to_state_index(next_x_index, next_y_index, next_b_index,
                                                                      self.com_params['safe_set'].shape)

                        # Compute the value for this action
                        value = self.cost_function_k[state_index, action, k] + self.value_function[next_state_index, k + 1]
                        empirical_value_of_state_action_pair += value / self.dp_params['samples_for_each_state_action_pair']
                    # Update the best action if the empirical value is better
                    if empirical_value_of_state_action_pair > best_value:
                        best_value = empirical_value_of_state_action_pair
                        best_action = action
                # Update the value function and optimal policy
                self.value_function[state_index, k] = best_value
                self.optimal_policy[state_index, k] = best_action
        print('DP recursion finished. Saving results.')
        # Save the value function and optimal policy
        np.save('value_function.npy', self.value_function)
        np.save('optimal_policy.npy', self.optimal_policy)

    def load_value_function_and_policy(self):
        """
        Loads the value function and optimal policy from saved files.
        """
        try:
            self.value_function = np.load('value_function.npy')
            self.optimal_policy = np.load('optimal_policy.npy')
            print("Value function and optimal policy loaded successfully.")
        except FileNotFoundError:
            print("Value function or optimal policy file not found. Please run the DP recursion first.")

    def run_dp_recursion(self):
        if self.COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY:
            self.value_function[:, self.dp_params['N']] = self.cost_function_N  # Set the terminal value function to the cost function at time N
            if self.dp_params['robustification'] == True:
                safe_set = self.com_params['safe_set_tightened']
                target_set = self.com_params['target_set_tightened']
            else:
                safe_set = self.com_params['safe_set']
                target_set = self.com_params['target_set']
            for k in tqdm(range(self.dp_params['N'] - 1, -1, -1)):
                self.value_function[:,k], self.optimal_policy[:,k] = optimized_dp_calculation_single_state_k(
                    self.dp_params['N'],
                    self.state_dim,
                    # safe_set_shape,
                    self.com_params['safe_set'].shape,
                    # hypercube_size_dp,
                    self.com_params['hypercube_size'],
                    # r_underline,
                    self.mpc_params['r_underline'],
                    self.transition_kernel_single_state,
                    self.dp_params['samples_for_each_state_action_pair'],
                    self.cost_function_k,
                    self.value_function[:,k],
                    self.value_function[:,k+1],  # Pass the arrays that will be modified in-place
                    self.optimal_policy[:,k],  # Pass the arrays that will be modified in-place
                    self.action_dim,
                    self.com_params['hypercube_size'],
                    safe_set,
                    target_set,
                    k,
                    self.dp_params['robustification'],
                )
            np.save('value_function.npy', self.value_function)
            np.save('optimal_policy.npy', self.optimal_policy)
            print('Dynamical programming recursion finished. Value function and optimal policy saved.')
        else:
            print('Not implemented yet for full kernel! Please set COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY to True to run the DP recursion for a single state.')

    def execute_optimal_policy(self, starting_time=0, verbose = True, terminate_upon_target_and_unsafe = True):
        """
        Executes the optimal policy from the initial state and returns the trajectory.
        """
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']

        initial_state = self.system_state.copy()
        # Reset MPC to initial state
        self.smpc_loop.reset(initial_system_state=initial_state, initial_compressor_state=self.compressor_state)
        # If the compressor state is not set, initialize it
        if self.compressor_state is None:
            initial_compressor_state = None
        else:
            initial_compressor_state = self.compressor_state

        trajectory = []
        reference_trajectory = []
        for trial in range(1):
            if verbose:
                plt.figure(trial)

            self.system_state = initial_state.copy()
            if initial_compressor_state is None:
                self.compressor_state = compressor_init(self.com_params, self.system_state)
            else:
                self.compressor_state = initial_compressor_state
            trajectory_compressor_states = []

            for k in tqdm(range(starting_time, self.dp_params['N'])):
                if (self.compressor_state == 2 or self.compressor_state == 0) and terminate_upon_target_and_unsafe:

                    if verbose:
                        tqdm.write(f"Terminating execution at time step {k} because compressor state is {self.compressor_state}.")
                    break

                # From the state index, compute the discrete x, y and b.
                x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(self.system_state[:2], self.hypercube_size)
                # Check if indices in bounds
                if x_index < 0:
                    x_index = 0
                elif x_index >= self.com_params['safe_set'].shape[1]:
                    x_index = self.com_params['safe_set'].shape[1] - 1
                if y_index < 0:
                    y_index = 0
                elif y_index >= self.com_params['safe_set'].shape[0]:
                    y_index = self.com_params['safe_set'].shape[0] - 1

                state_index = convert_xyb_to_state_index(x_index, y_index, self.compressor_state, self.com_params['safe_set'].shape)

                action = self.optimal_policy[state_index, k]

                if verbose:
                    tqdm.write(f"\nExecuting action: {action} for state index: {state_index} at time step: {k} with value function: {self.value_function[state_index, k]}")

                next_state, reward, done, truncated, info, step_trajectory, reference, q_x, q_y = self.smpc_loop.step(action, RETURN_DEBUG_INFORMATION=True)
                self.system_state = step_trajectory[-1]
                self.compressor_state = next_state['b']
                trajectory.extend(step_trajectory)
                reference_trajectory.append(reference)
                trajectory_compressor_states.append(self.compressor_state)

                if verbose:
                    plt.plot(reference[1, :], reference[0, :], linestyle='--', color=colors[k % len(colors)],
                             label='Reference Trajectory')
                    step_trajectory = np.array(step_trajectory)
                    plt.plot(step_trajectory[:, 1], step_trajectory[:, 0], color=colors[k % len(colors)])


            trajectory = np.array(trajectory)
            reference_trajectory = np.concatenate(reference_trajectory, axis=1)
            # After the loop
            # Plot the trajectories
          #  plt.plot(trajectory[:, 1], trajectory[:, 0])
            if verbose:
                # Labels and title
                plt.xlabel('Y Position (m)')
                plt.ylabel('X Position (m)')
                plt.title('Trajectory following optimal policy')

                # Define image extent with y-axis increasing upwards
                x_extent = self.com_params['safe_set'].shape[1] * self.hypercube_size[0]
                y_extent = self.com_params['safe_set'].shape[0] * self.hypercube_size[1]

                # Plot the safe and target sets with corrected extent
                plt.imshow(self.com_params['safe_set'], cmap='Greens', alpha=0.3,
                           origin='lower',
                           extent=(0, x_extent, 0, y_extent))

                plt.imshow(self.com_params['target_set'], cmap='Reds', alpha=0.3,
                           origin='lower',
                           extent=(0, x_extent, 0, y_extent))

                ax = plt.gca()

                # Set major ticks for a coarser grid (e.g., every 10 pixels)
                ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0] * 10))
                ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1] * 10))

                # Set minor ticks for the pixel-level grid
                ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0]), minor=True)
                ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1]), minor=True)

                # Draw the major grid lines
                plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)

                # Draw the minor grid lines
                plt.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)

                # No need to invert the axis now
                plt.gca().invert_yaxis()

                plt.show(block=True)
            return self.compressor_state, trajectory, reference_trajectory

    def animateValueFunctionOverTime(self):
        """
            Animates the value function over time steps using imshow and sleep for delay.
        """

        plt.figure("Animated Value Function")
        # Labels and title
        plt.xlabel('Y Position (m)')
        plt.ylabel('X Position (m)')
        plt.title('Trajectory following optimal policy')

        # Define image extent with y-axis increasing upwards
        x_extent = self.com_params['safe_set'].shape[1] * self.hypercube_size[0]
        y_extent = self.com_params['safe_set'].shape[0] * self.hypercube_size[1]

        ax = plt.gca()

        plt.imshow(self.value_function[:, 0].reshape(self.com_params['safe_set'].shape[0],
                                                     self.com_params['safe_set'].shape[1], 3).max(axis=2),
                   cmap='viridis',
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
        plt.colorbar(label='Reach-Avoid Probability')
        # Set major ticks for a coarser grid (e.g., every 10 pixels)
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0] * 10))
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1] * 10))

        # Set minor ticks for the pixel-level grid
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0]), minor=True)
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1]), minor=True)

        # Draw the major grid lines
        plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)

        # Draw the minor grid lines
        plt.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)

        # No need to invert the axis now
        plt.gca().invert_yaxis()
        while True:
            for k in range(self.dp_params['N']+1):
                if k < self.dp_params['N']:
                    # Only plot the value function that belongs to the compressor state b=1
                    indices = np.arange(self.state_dim_x * self.state_dim_y,
                                                         self.state_dim_x * self.state_dim_y * 2)
                    plt.imshow(self.value_function[indices, k].reshape(self.com_params['safe_set'].shape[0],
                                                                       self.com_params['safe_set'].shape[1]),
                               cmap='viridis', origin='lower',
                               extent=(0, x_extent, 0, y_extent))
                else:
                    plt.imshow(self.com_params['target_set'],
                               cmap='viridis', origin='lower',
                               extent=(0, x_extent, 0, y_extent))

                #plt.imshow(self.value_function[, k].reshape(self.com_params['safe_set'].shape[0], self.com_params['safe_set'].shape[1], 3).max(axis=2), cmap='viridis', origin='lower')

                plt.gca().invert_yaxis()
                plt.title(f'Value Function at Time Step {k}')
                plt.pause(0.25)

    def empirically_evaluate_success_of_policy(self, num_trials= 100, starting_time = 0, mode="RA"):
        """
        Evaluates the safety of the policy by executing it multiple times and checking if it stays within the safe set.
        """
        trajectory_list = []
        success_count = 0
        cost_avg = 0
        unsafe_count = 0
        initial_state = self.system_state.copy()
        # If the compressor state is not set, initialize it
        if self.compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)
        initial_compressor_state = self.compressor_state

        x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(initial_state[:2], self.hypercube_size)
        state_index = convert_xyb_to_state_index(x_index, y_index, initial_compressor_state, self.com_params['safe_set'].shape)
        print(f"Value function at initial state and time step {starting_time}: {self.value_function[state_index, starting_time]}")


        distance_matrix = np.zeros((self.state_dim_x, self.state_dim_y))
        center_x = self.state_dim_x / 2
        center_y = self.state_dim_y / 2
        for x_idx in range(self.state_dim_x):
            for y_idx in range(self.state_dim_y):
                distance_matrix[x_idx, y_idx] = np.sqrt((x_idx - center_x) ** 2 + (y_idx - center_y) ** 2)
        # Normalize the distance matrix to have values between 0 and 1
        max_distance = np.max(distance_matrix)
        distance_matrix /= max_distance

        for _ in range(num_trials):
            print(f"\nExecuting trial {_+1} of {num_trials}.")
            self.system_state = initial_state.copy()
            self.compressor_state = initial_compressor_state
            self.smpc_loop.reset(initial_system_state=initial_state, initial_compressor_state=initial_compressor_state)

            compressor_state, trajectory, reference_trajectory = self.execute_optimal_policy(starting_time=starting_time, verbose=False, terminate_upon_target_and_unsafe=True)
            trial_info = [compressor_state, trajectory]
            if compressor_state == 2 and mode=="RA" or compressor_state>=0 and mode=="A":
                success_count += 1
            if compressor_state == 0:
                unsafe_count += 1

            cost_of_run = 0
            # evaluate cost of trajectory as squared distance from the center until the state boundaries are violated or the unsafe or target set are entered
            # loop over trajectory:
            for timestep in range(trajectory.shape[0]):
                x = trajectory[timestep, 0]
                y = trajectory[timestep, 1]

                # convert x,y into index
                x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(np.array([x, y]),
                                                                                    self.hypercube_size)
                # Clip x and y index within bounds
                x_index = np.clip(x_index, 0, self.state_dim_x - 1)
                y_index = np.clip(y_index, 0, self.state_dim_y - 1)

                cost_of_run += distance_matrix[x_index, y_index]*self.sim_params['dt_sim']
            cost_avg += cost_of_run

            trajectory_list.append(trial_info)

        # Print all trajectories, either red if unsuccessful, and green if successful
        plt.figure("Empirical Evaluation of Optimal Policy")
        for trial_info in trajectory_list:
            compressor_state = trial_info[0]
            trajectory = trial_info[1]
            if compressor_state == 2 and mode=="RA":
                # cut the trajectory when it enters the target for the first time
                x_coord = (trajectory[:,0] / self.hypercube_size[0]).astype(int)
                # clip x_coords to be in bounds
                x_coord = np.clip(x_coord, 0, self.com_params['target_set'].shape[0]-1)
                y_coord = (trajectory[:,1] / self.hypercube_size[1]).astype(int)
                y_coord = np.clip(y_coord, 0, self.com_params['target_set'].shape[1]-1)
                in_target = self.com_params['target_set'][ x_coord,
                                                            y_coord] > 0
                first_target_index = np.argmax(in_target)
                if first_target_index == trajectory.shape[0]:
                    first_target_index = trajectory.shape[0] - 1
                trajectory = trajectory[:first_target_index+1, :]

                plt.plot(trajectory[:, 1], trajectory[:, 0], color='g', alpha=0.3)
            elif compressor_state >= 0 and mode == "A":
                plt.plot(trajectory[:, 1], trajectory[:, 0], color='g', alpha=0.3)
            else:
                # cut the trajectory when it enters the unsafe set for the first time
                # When it reached neither the unsafe nor the target set completely, plot full trajectory

                x_coord = (trajectory[:,0] / self.hypercube_size[0]).astype(int)
                # clip x_coords to be in bounds
                x_coord = np.clip(x_coord, 0, self.com_params['target_set'].shape[0]-1)
                y_coord = (trajectory[:,1] / self.hypercube_size[1]).astype(int)
                y_coord = np.clip(y_coord, 0, self.com_params['target_set'].shape[1]-1)
                in_unsafe = self.com_params['safe_set'][ x_coord,
                                                            y_coord] == 0
                first_unsafe_index = np.argmax(in_unsafe)
                if first_unsafe_index == trajectory.shape[0]:
                    first_unsafe_index = trajectory.shape[0] - 1
                trajectory = trajectory[:first_unsafe_index+1, :]


                plt.plot(trajectory[:, 1], trajectory[:, 0], color='r', alpha=0.3)
        # Labels and title
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        #plt.title('Empirical Evaluation of Optimal Policy Trajectories')
        # Define image extent with y-axis increasing upwards
        x_extent = self.com_params['safe_set'].shape[1] * self.hypercube_size[0]
        y_extent = self.com_params['safe_set'].shape[0] * self.hypercube_size[1]
        ax = plt.gca()
        plt.imshow(1-self.com_params['safe_set'], cmap='Reds', alpha=0.3,
                     origin='lower',
                        extent=(0, x_extent, 0, y_extent))
        plt.imshow(self.com_params['target_set'], cmap='Greens', alpha=0.3,
                        origin='lower',
                        extent=(0, x_extent, 0, y_extent))
        # Set major ticks for a coarser grid (e.g., every 10 pixels)
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0] * 10))
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1] * 10))
        # Set minor ticks for the pixel-level grid
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0]), minor=True)
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1]), minor=True)
        # Draw the major grid lines
        plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)
        # Draw the minor grid lines
        plt.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)
        # No need to invert the axis now
        plt.gca().invert_yaxis()
        # Safe figure under title traj_eval_NAME_OF_MAP

        plt.savefig(f'figs/traj_eval.png', dpi=1000)
#        plt.savefig('figs/trajectory_evaluation.png', dpi=1000)
        plt.show(block=True)

        # safe trajectory list

        with open('trajectory_evaluation_list.pkl', 'wb') as f:
            pickle.dump(trajectory_list, f)

        print(f"Number of successfull executions: {success_count}")
        print(f"Number of unsafe executions: {unsafe_count}")
        print(f"Number of unsuccessfull but safe executions: {num_trials - success_count - unsafe_count}")
        print(f"Success rate: {success_count / num_trials * 100:.2f}%")
        print(f"Average cost of executions: {cost_avg/num_trials}")

    def animate_a_successfull_trajectory(self, initial_time=0):
        initial_state = self.system_state.copy()
        # If the compressor state is not set, initialize it
        if self.compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)
        initial_compressor_state = self.compressor_state

        # --- Successful Run Loop ---
        while True:
            self.system_state = initial_state.copy()
            self.compressor_state = initial_compressor_state
            self.smpc_loop.reset(initial_system_state=initial_state, initial_compressor_state=initial_compressor_state)
            print("Executing optimal policy to animate a successful trajectory.")
            b_idx_final, trajectory, reference_trajectory = self.execute_optimal_policy(initial_time, verbose=False)
            if b_idx_final == 2:
                print("Successful run. Plotting.")
                break
            elif b_idx_final == 0:
                print("Unsuccessful run. Entered unsafe set. Trying again.")
            else:
                print("Unsuccessful run. Safe, but did not reach target. Trying again.")

        plt.ion()  # Turn on interactive mode for live plotting
        plt.figure("Animated Trajectory")
        ax = plt.gca()
        while True:
            # TODO need to reset plot here, but I do not know how
            #plt.pause(15)
            #         plt.gca().invert_yaxis()

            # Set up the static background elements once
            # Corrected: Swapped x and y extents to match the axis labels.
            x_extent = self.com_params['safe_set'].shape[1] * self.hypercube_size[0]
            y_extent = self.com_params['safe_set'].shape[0] * self.hypercube_size[1]

            # Corrected: Swapped axis labels to align with standard (X, Y) plotting.
            ax.set_xlabel('X Position (m)')
            ax.set_ylabel('Y Position (m)')

            # Plot safe and target sets
            # The 'origin' parameter is 'lower' by default, which is usually correct.
            # No changes are needed here.

            plt.imshow(1 - self.com_params['safe_set'], cmap='Reds', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))
            plt.imshow(self.com_params['target_set'], cmap='Greens', alpha=0.3,
                       origin='lower',
                       extent=(0, x_extent, 0, y_extent))

            # Grid setup
            ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0] * 10))
            ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1] * 10))
            ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0]), minor=True)
            ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1]), minor=True)
            ax.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)
            ax.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)

            # Initialize line artists for animation
            line_red, = ax.plot([], [], color='r', label='Quadcopter Trajectory')
            # Invert y axis
            ax.invert_yaxis()

            # --- Animation Loop ---
            k = 0

            for j in range(trajectory.shape[0] // self.sim_params['simulation_steps_per_input']):
                if j % (self.mpc_params['J']) == 0:
                    # Corrected: Swapped ref coordinates to match (X, Y) standard.
                    ref = reference_trajectory[0:2, (self.mpc_params['J'] + 1) * k:(self.mpc_params['J'] + 1) * (k + 1)]

                    # Plot each segment individually using Line2D
                    for i in range(ref.shape[1] - 1):
                        # Corrected: Swapped x_vals and y_vals to match (X, Y) standard.
                        x_vals = [ref[1, i], ref[1, i + 1]]
                        y_vals = [ref[0, i], ref[0, i + 1]]
                        line = Line2D(x_vals, y_vals, color='b')
                        ax.add_line(line)

                    #ax.set_title(f'Animated Trajectory following optimal policy, Time-step: {k}')
                    k += 1

                # Update the red line to include the new step
                upper_index = (j + 1) * (self.sim_params['simulation_steps_per_input'])
                # Corrected: Swapped trajectory coordinates to match (X, Y) standard.
                line_red.set_data(trajectory[:upper_index, 1], trajectory[:upper_index, 0])

                # Redraw the plot
                plt.show(block=False)


                #fig.canvas.draw()
                #fig.canvas.flush_events()


                plt.pause(0.001)
            break
        # Save figure
        plt.savefig('figs/animated_successful_trajectory.png', dpi=1000)

    # JCC Functions:
    def run_dp_recursion_jcc(self):
        # Initialize compressor state
        self.compressor_state = compressor_init(self.com_params, self.system_state[:2])
        # For every kappa, memorize the safety, cost, policy and value functions
        solution_at_kappa = []
        for kappa in [4, 6, 8, 10]:
            self.set_cost_function_to_jcc_min_time_reach_avoidance(kappa)
            value_function_safety = np.zeros((self.state_dim, self.dp_params['N'] + 1))  # Initialize value function as a 2D matrix
            value_function_cost = np.zeros((self.state_dim, self.dp_params['N'] + 1))  # Initialize value function as a 2D matrix

            self.value_function[:, self.dp_params['N']] = self.cost_function_N.copy()  # Set the terminal value function to the cost function at time N
            value_function_safety[:, self.dp_params['N']] = self.cost_function_N.copy()/kappa  # Set the terminal value function to the cost function at time N
            # Cost value function is zero at terminal time
            if self.dp_params['robustification'] == True:
                safe_set = self.com_params['safe_set_tightened']
                target_set = self.com_params['target_set_tightened']
            else:
                safe_set = self.com_params['safe_set']
                target_set = self.com_params['target_set']

            #value_function_k, value_function_k_safety, value_function_k_cost, optimal_policy_k
            for k in tqdm(range(self.dp_params['N'] - 1, -1, -1)):
                self.value_function[:, k], value_function_safety[:, k], value_function_cost[:, k], self.optimal_policy[:, k] = optimized_dp_calculation_single_state_k_jcc(
                    self.dp_params['N'],
                    self.state_dim,
                    # safe_set_shape,
                    self.com_params['safe_set'].shape,
                    # hypercube_size_dp,
                    self.com_params['hypercube_size'],
                    # r_underline,
                    self.mpc_params['r_underline'],
                    self.transition_kernel_single_state,
                    self.dp_params['samples_for_each_state_action_pair'],
                    self.cost_function_k,
                    self.value_function[:, k],
                    value_function_safety[:, k],
                    value_function_cost[:, k],
                    self.value_function[:, k + 1],  # Pass the arrays that will be modified in-place
                    value_function_safety[:, k + 1],  # Pass the arrays that will be modified in-place
                    value_function_cost[:, k + 1],  # Pass the arrays that will be modified in-place
                    self.optimal_policy[:, k],  # Pass the arrays that will be modified in-place
                    self.action_dim,
                    self.com_params['hypercube_size'],
                    safe_set,
                    target_set,
                    k,
                    self.dp_params['robustification'],
                )
                #x_index: int, y_index: int, b_index: int, safe_set_shape: tuple
            # x_idx, y_idx = convert_continuous_xy_state_to_discrete_xy_index(self.system_state[:2], self.hypercube_size)
            # print(f"At kappa={kappa}, initial state indices: x_idx={x_idx}, y_idx={y_idx}, compressor_state={self.compressor_state}")
            # initial_state_index = convert_xyb_to_state_index(
            #     x_idx,
            #     y_idx,
            #     self.compressor_state,
            #     self.com_params['safe_set'].shape)
            solution_at_kappa.append((kappa, value_function_safety.copy(), value_function_cost.copy(), self.value_function.copy(), self.optimal_policy.copy()))

        # save solution_at_kappa, which is not a numpy array
        with open('solutions_at_kappa.pkl', 'wb') as f:
            pickle.dump(solution_at_kappa, f)
        print('Dynamical programming recursion finished. Value function and optimal policy saved.')
        return solution_at_kappa

    def empirically_evaluate_success_of_policy_jcc(self, policy, num_trials= 100, starting_time = 0):
        """
        Evaluates the safety of the policy by executing it multiple times and checking if it stays within the safe set.
        """
        # todo compute cost of trajectories
        self.optimal_policy = policy
        trajectory_list = []
        success_count = 0
        unsafe_count = 0
        cost_avg = 0
        initial_state = self.system_state.copy()
        # If the compressor state is not set, initialize it
        if self.compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)
        initial_compressor_state = self.compressor_state

        x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(initial_state[:2], self.hypercube_size)
        state_index = convert_xyb_to_state_index(x_index, y_index, initial_compressor_state, self.com_params['safe_set'].shape)
        print(f"Value function at initial state and time step {starting_time}: {self.value_function[state_index, starting_time]}")


        distance_matrix = np.zeros((self.state_dim_x, self.state_dim_y))
        center_x = self.state_dim_x / 2
        center_y = self.state_dim_y / 2
        for x_idx in range(self.state_dim_x):
            for y_idx in range(self.state_dim_y):
                distance_matrix[x_idx, y_idx] = np.sqrt((x_idx - center_x) ** 2 + (y_idx - center_y) ** 2)
        # Normalize the distance matrix to have values between 0 and 1
        max_distance = np.max(distance_matrix)
        distance_matrix /= max_distance

        for _ in range(num_trials):
            print(f"\nExecuting trial {_+1} of {num_trials}.")
            self.system_state = initial_state.copy()
            self.compressor_state = initial_compressor_state
            self.smpc_loop.reset(initial_system_state=initial_state, initial_compressor_state=initial_compressor_state)

            compressor_state, trajectory, reference_trajectory = self.execute_optimal_policy(starting_time=starting_time, verbose=False, terminate_upon_target_and_unsafe=True)
            trial_info = [compressor_state, trajectory]
            if compressor_state == 2:
                success_count += 1
            if compressor_state == 0:
                unsafe_count += 1


            cost_of_run = 0
            # evaluate cost of trajectory as squared distance from the center until the state boundaries are violated or the unsafe or target set are entered
            # loop over trajectory:
            for timestep in range(trajectory.shape[0]):
                x = trajectory[timestep,0]
                y = trajectory[timestep,1]

                # convert x,y into index
                x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(np.array([x, y]), self.hypercube_size)
                # Clip x and y index within bounds
                x_index = np.clip(x_index, 0, self.state_dim_x - 1)
                y_index = np.clip(y_index, 0, self.state_dim_y - 1)

                cost_of_run += distance_matrix[x_index, y_index]*self.sim_params['dt_sim']
            cost_avg += cost_of_run

            trajectory_list.append(trial_info)

        # Print all trajectories, either red if unsuccessful, and green if successful
        plt.figure("Empirical Evaluation of Optimal Policy")
        for trial_info in trajectory_list:
            compressor_state = trial_info[0]
            trajectory = trial_info[1]
            if compressor_state == 2:
                # cut the trajectory when it enters the target for the first time
                x_coord = (trajectory[:,0] / self.hypercube_size[0]).astype(int)
                # clip x_coords to be in bounds
                x_coord = np.clip(x_coord, 0, self.com_params['target_set'].shape[0]-1)
                y_coord = (trajectory[:,1] / self.hypercube_size[1]).astype(int)
                y_coord = np.clip(y_coord, 0, self.com_params['target_set'].shape[1]-1)
                in_target = self.com_params['target_set'][ x_coord,
                                                            y_coord] > 0
                first_target_index = np.argmax(in_target)
                if first_target_index == trajectory.shape[0]:
                    first_target_index = trajectory.shape[0] - 1
                trajectory = trajectory[:first_target_index+1, :]

                plt.plot(trajectory[:, 1], trajectory[:, 0], color='g', alpha=0.3)
            else:
                # cut the trajectory when it enters the unsafe set for the first time
                # When it reached neither the unsafe nor the target set completely, plot full trajectory

                x_coord = (trajectory[:,0] / self.hypercube_size[0]).astype(int)
                # clip x_coords to be in bounds
                # in_unsafe is also true if boundaries are violated
                in_unsafe = (x_coord < 0) | (x_coord >= self.com_params['target_set'].shape[0])

                # same for y
                in_unsafe = in_unsafe | (trajectory[:,1] < 0) | (trajectory[:,1] >= self.com_params['target_set'].shape[1] * self.hypercube_size[1])
                # Clip coords
                x_coord = np.clip(x_coord, 0, self.com_params['target_set'].shape[0]-1)
                y_coord = (trajectory[:,1] / self.hypercube_size[1]).astype(int)
                y_coord = np.clip(y_coord, 0, self.com_params['target_set'].shape[1]-1)
                # check if safe in map
                in_unsafe = in_unsafe | (self.com_params['safe_set'][ x_coord,
                                                            y_coord] == 0)

                first_unsafe_index = np.argmax(in_unsafe)
                if first_unsafe_index == trajectory.shape[0]:
                    first_unsafe_index = trajectory.shape[0] - 1
                trajectory = trajectory[:first_unsafe_index+1, :]


                plt.plot(trajectory[:, 1], trajectory[:, 0], color='r', alpha=0.3)
        # Labels and title
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        #plt.title('Empirical Evaluation of Optimal Policy Trajectories')
        # Define image extent with y-axis increasing upwards
        x_extent = self.com_params['safe_set'].shape[1] * self.hypercube_size[0]
        y_extent = self.com_params['safe_set'].shape[0] * self.hypercube_size[1]
        ax = plt.gca()
        plt.imshow(1-self.com_params['safe_set'], cmap='Reds', alpha=0.3,
                     origin='lower',
                        extent=(0, x_extent, 0, y_extent))
        plt.imshow(self.com_params['target_set'], cmap='Greens', alpha=0.3,
                        origin='lower',
                        extent=(0, x_extent, 0, y_extent))
        # Set major ticks for a coarser grid (e.g., every 10 pixels)
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0] * 10))
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1] * 10))
        # Set minor ticks for the pixel-level grid
        ax.set_xticks(np.arange(0, x_extent, self.hypercube_size[0]), minor=True)
        ax.set_yticks(np.arange(0, y_extent, self.hypercube_size[1]), minor=True)
        # Draw the major grid lines
        plt.grid(True, which='major', color='black', linestyle='-', linewidth=0.8)
        # Draw the minor grid lines
        plt.grid(True, which='minor', color='gray', linestyle=':', linewidth=0.5)
        # No need to invert the axis now
        plt.gca().invert_yaxis()
        # Safe figure
        plt.savefig('empirical_evaluation_optimal_policy_jcc.png')
        plt.show(block=True)

        # safe trajectory list

        with open('trajectory_evaluation_list.pkl', 'wb') as f:
            pickle.dump(trajectory_list, f)

        print(f"Number of successfull executions: {success_count}")
        print(f"Number of unsafe executions: {unsafe_count}")
        print(f"Number of unsuccessfull but safe executions: {num_trials - success_count - unsafe_count}")
        print(f"Success rate: {success_count / num_trials * 100:.2f}%")
        print(f"Average cost of executions: {cost_avg}")

    def load_solution_at_kappa(self):
        """
        Loads the solution at kappa from saved files.
        """
        try:
            with open('solutions_at_kappa.pkl', 'rb') as f:
                solution_at_kappa = pickle.load(f)
            print("Solution at kappa loaded successfully.")
            return solution_at_kappa
        except FileNotFoundError:
            print("Solution at kappa file not found. Please run the DP recursion first.")
            return None

    def plot_pareto_curve(self, solution_at_kappa):
        kappas = []
        safeties = []
        costs = []

        # Define self.compressor_state if undefined
        if self.compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)

        inital_state_idx = convert_xyb_to_state_index(
            *convert_continuous_xy_state_to_discrete_xy_index(
                self.system_state[:2], self.hypercube_size),
            self.compressor_state,
            self.com_params['safe_set'].shape
        )

        for (kappa, safety, cost, _, _) in solution_at_kappa:
            kappas.append(kappa)
            safeties.append(safety[inital_state_idx,0])
            costs.append(-cost[inital_state_idx,0])

        # Plot Pareto front but label every datapoint with the associated kappa
        plt.figure("Pareto Front")
        plt.plot(costs, safeties, marker='o', color='black')
        print("Costs:", costs)        
        print("Safeties:", safeties)
        

        # Adjust label positions to make them more spread out
        x_offset_base = -0.9  # Adjust this value as needed
        y_offset_base = -0.0  # Adjust this value as needed

        for i, kappa in enumerate(kappas):
            x_offset = x_offset_base
            y_offset = y_offset_base
            if kappa == 10:
                y_offset += 0.075
                x_offset += 0.5
            if kappa == 4:
                y_offset += .05
                x_offset += 0.3
            plt.text(costs[i] + x_offset, safeties[i] + y_offset, rf"$\kappa={kappa:.2f}$", color='black')

        plt.xlabel('Expected Reward', labelpad=10)  # Add padding to the xlabel
        plt.ylabel('Reach-Avoid Probability')

        # Customize the axes to resemble school-style xy diagrams
        ax = plt.gca()
        ax.spines['top'].set_visible(False)  # Remove the top boundary
        ax.spines['right'].set_visible(False)  # Remove the right boundary
        ax.spines['left'].set_position(('data', 0))  # Set y-axis to cut the x-axis at 0
        ax.spines['bottom'].set_position('zero')  # Set x-axis to intersect at the origin

        # Set ticks to extend in both positive and negative directions
        ax.xaxis.set_ticks_position('bottom')
        ax.yaxis.set_ticks_position('left')
        plt.xlim( - 0.1, max(costs) + .1)

        # Remove the grid
        plt.grid(False)

        # Set plot size and adjust margins to ensure labels are visible
        fig = plt.gcf()
        fig.set_size_inches(6, 2)
        plt.subplots_adjust(bottom=0.3)  # Increase bottom margin to make space for xlabel

        plt.savefig('figs/pareto_front.png', dpi=1000)
        plt.show(block=True)
        # Save as png

    def plot_jcc_pareto_front(solution_at_kappa):
        kappas = []
        safeties = []
        costs = []
        for (kappa, safety, cost, _, _) in solution_at_kappa:
            kappas.append(kappa)
            safeties.append(safety[0])