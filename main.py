import numpy as np

from quadcopter_dynamics import test_quadcopter_dynamics
from smpc import test_smpc
import smpc_gym
import dynamic_programming_planner_fast
import time
from dynamic_programming_planner_fast import convert_continuous_xy_state_to_discrete_xy_index, convert_xyb_to_state_index
from parameters import *

if __name__ == '__main__':
    #### Full Pipeline:
    initial_state = np.zeros((12,), dtype=np.float32)
    initial_state[0:2] = [0.5, 0.5]  # Set initial position to (0.5, 0.5)

    #smpc_env = smpc_gym.MPCEnv(seed=42, initial_system_state=initial_state)
    #smpc_env.test_smpc_module()

    # The DP module contains functions to compute the transition kernel of the closed loop system, to run DP and evaluate the control architecture
    dp_planner = dynamic_programming_planner_fast.DynamicProgrammingPlanner(seed=42, initial_system_state=initial_state,
                                                                        COMPUTE_KERNEL_FOR_A_SINGLE_STATE_ONLY=True)

    # One can either load a transition kernel from the file, or compute a new one:
    #dp_planner.compute_kernel()
    dp_planner.load_kernel()

    # One can set the reward function of the MPC to max reach-avoidance or max-avoidance (not used for the paper)
    dp_planner.set_cost_function_to_max_reach_avoidance()
    #dp_planner.set_cost_function_to_max_avoidance()

    # One can then run DP, or load the value function and policy from file (if DP was already run before)
    #dp_planner.run_dp_recursion()
    dp_planner.load_value_function_and_policy()

    # Different functions to visualize the results and evaluate the policy:
    #dp_planner.smpc_loop.plot_references_generated_by_commands()
    #dp_planner.animateValueFunctionOverTime()
    #dp_planner.execute_optimal_policy()
    #dp_planner.animate_a_successfull_trajectory(0)
    #dp_planner.empirically_evaluate_success_of_policy()

    ####################################################################################################################
    # Similar functionalities were implemented to solve joint chance constrained optimal control problems:
    #solution_at_kappa = dp_planner.run_dp_recursion_jcc()
    solution_at_kappa = dp_planner.load_solution_at_kappa()

    # Plotting results:
    dp_planner.plot_pareto_curve(solution_at_kappa)
    #policy_to_be_tested = solution_at_kappa[1][4]  # pick kappa index 1 for testing
    #dp_planner.empirically_evaluate_success_of_policy_jcc(starting_time=0, policy=policy_to_be_tested)

    # Print Pareto Front for the initial state:
    # for kappa_idx in range(len(solution_at_kappa)):
    #     dp_planner.optimal_policy = solution_at_kappa[kappa_idx][4]
    #
    #     initial_state = dp_planner.system_state.copy()
    #     x_index, y_index = convert_continuous_xy_state_to_discrete_xy_index(initial_state[:2], dp_planner.hypercube_size)
    #     initial_compressor_state = 1
    #     state_index = convert_xyb_to_state_index(x_index, y_index, initial_compressor_state, dp_planner.com_params['safe_set'].shape)
    #     value_function_safety = solution_at_kappa[kappa_idx][1]
    #     value_function_cost = solution_at_kappa[kappa_idx][2]
    #     print("at Kappa index:", kappa_idx)
    #     print(f"Safety at initial state and time step {0}: {value_function_safety[state_index, 0]}")
    #     print(f"Cost at initial state and time step {0}: {value_function_cost[state_index, 0]}")