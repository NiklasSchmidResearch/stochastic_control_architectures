import gymnasium as gym
from gymnasium import spaces
import numpy as np

from parameters import load_parameters
from smpc import shrinking_horizon_SMPC
from compressor_dynamics import compressor_step, compressor_init


import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# This class builds the interface from the planner to the MPC.
# It is a Gymnasium environment that simulates the MPC control process.
# The input space is the command index, and the output space is the upper system and compressor state.
#
# init:
# # The initialization takes the current system state and a random seed as inputs.
# # It then loads the world, system and MPC parameters from parameters.py, and computes the initial compressor state.
# # Finally, it generates a list of commands for the MPC controller.
#
# step:
# # The step function takes a command index as an argument. It then applies a receding horizon MPC, which is parametrized by the command index.
# # At the MPC terminal time, it returns the system state, compressor state, reward, and done flag.
#
# reset:
# # The class stores the full dimensional system state. The system state and can be reset using the reset function.
#
# reset_seed:
# # The reset_seed function resets the random seed for reproducibility.
#
# reward:
# # The reward function returns the closed loop cost in terms of the MPC objective.
class MPCEnv(gym.Env):
    def __init__(self, seed: int = 42, initial_system_state = np.zeros((12,), dtype=np.float32), initial_compressor_state=None):
        super(MPCEnv, self).__init__()


        # Set the random seed for reproducibility
        self.seed = seed

        # Load parameters from mpc_params
        self.com_params, self.dp_params, self.mpc_params, self.sim_params = load_parameters()

        if self.dp_params["INCLUDE_VELOCITY_IN_PLANNER"]:
            self.upper_state_dim = 4    # If velocity is included, the upper state dimension is 4 (x, y, v_x, v_y)
        else:
            self.upper_state_dim = 2    # If velocity is not included, the upper state dimension is 2 (x, y)

        # Define the observation space (xy-position, xy-velocity, b)
        self.observation_space = spaces.Dict({
            "x_upper": spaces.Box(
                low=np.array([-np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float32),
                high=np.array([np.inf, np.inf, np.inf, np.inf], dtype=np.float32),
                dtype=np.float32
            ),
            "b": spaces.Discrete(3)
        })

        # Define the action space (commands)
        self.action_space = spaces.Discrete(self.dp_params["M_a"])

        # Initialize state
        self.system_state = initial_system_state
        if initial_compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)
        else:
            self.compressor_state = int(initial_compressor_state)

        self.output_state = {
            "x_upper": self.system_state[:self.upper_state_dim].astype(np.float32),  # Assuming the first upper_state_dim elements are the upper system state
            "b": self.compressor_state
        }

        # Initialize the command list
        self.command_list = self.generate_new_command_list()


    def step(self, action, RETURN_DEBUG_INFORMATION = False):

        # Generate constraints and references from command
        reference = np.zeros( (12,self.mpc_params['J']+1), dtype=np.float32)  # Reference trajectory
        upper_layer_constraints = None
        if self.dp_params['command_type'] == 'reference_and_Q':
            command = self.command_list[action]
            reference_position_xy = np.zeros((2, self.mpc_params['J'] + 1), dtype=np.float32)
            reference_position_xy[:,0] = self.system_state[0:self.upper_state_dim].astype(np.float32)  # Assuming the first upper_state_dim elements are the upper system state
            reference[:, 0] = np.concatenate((reference_position_xy[:,0], self.mpc_params['r_underline']), axis=0)
            # Adding reference_position_xy to the full 12 dimensional reference list by adding
            d=0.95
            for j in range(self.mpc_params['J']):
                reference_position_xy[:,j+1] = np.array( [reference_position_xy[:,j][0] + d**j*command['v_x'] * self.mpc_params['delta_t'],
                                                       reference_position_xy[:,j][1] + d**j*command['v_y'] * self.mpc_params['delta_t']] )
                reference[:, j+1] = np.concatenate((reference_position_xy[:,j], self.mpc_params['r_underline']), axis=0)
            Q = self.mpc_params['MPC_Q'].copy()
            Q[0, 0] = command['q_x']
            Q[1, 1] = command['q_y']
            R = self.mpc_params['MPC_R']  # R is MPC_R from MPC params

        # Call the shrinking horizon MPC function to get the next state
        terminal_state, state_trajectory, reward = shrinking_horizon_SMPC(self.dp_params, self.mpc_params, self.sim_params, self.system_state, reference, Q, R, upper_layer_constraints)

        self.compressor_state = compressor_step(self.com_params, state_trajectory, self.compressor_state)

        self.system_state = terminal_state

        self.output_state = {
            "x_upper": self.system_state[:self.upper_state_dim].astype(np.float32),  # Assuming the first upper_state_dim elements are the upper system state
            "b": self.compressor_state
        }

        # An info dictionary is usually empty or contains episode-specific debugging info
        info = {}

        done = 1
        if RETURN_DEBUG_INFORMATION:
            return self.output_state, reward, done, False, info, state_trajectory, reference, command['q_x'], command['q_y']
        else:
            return self.output_state, reward, done, False, info  # Gymnasium step returns (obs, reward, terminated, truncated, info)

    def reset(self, initial_system_state = np.zeros((12,), dtype=np.float32), initial_compressor_state=None):
        super().reset()

        # Reset the environment to its initial state
        self.system_state = initial_system_state

        if initial_compressor_state is None:
            self.compressor_state = compressor_init(self.com_params, self.system_state)
        else:
            self.compressor_state = int(initial_compressor_state)

        self.output_state = {
            "x_upper": self.system_state[:self.upper_state_dim].astype(np.float32),  # Assuming the first upper_state_dim elements are the upper system state
            "b": self.compressor_state
        }

        return self.output_state, {}  # Gymnasium reset returns (initial_observation, info)

    def reset_seed(self, options=None):
        """
        Reset the random seed for reproducibility.
        """
        np.random.seed(self.seed)

    def generate_new_command_list(self):
        """
        Generate a list of commands for the MPC controller.
        """
        mean = 0.0
        std = 0.3

        command_list= []  # Reset the command list
        for i in range(self.dp_params['M_a']):
            if self.dp_params['command_type'] == 'reference_and_Q': #   This command type is always feasible!
                command = {
                    "v_x": np.random.normal(loc=mean, scale=std, size=None),
                    "v_y": np.random.normal(loc=mean, scale=std, size=None),
                    "q_x": 1000*np.random.uniform(),
                    "q_y": 1000*np.random.uniform(),
                }

            command_list.append(command)
        return command_list

    def test_smpc_module(self):
        """
        Test the SMPC module by running a few steps in the environment.
        """
        # TODO: Also plot binary dynamics here!
        fig = plt.figure(0)
        plt.subplot(111)
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']

        state_trajectory = []
        reference_trajectory = []
        q_x_trajectory = []
        q_y_trajectory = []
        for k in range(10):
            action = self.action_space.sample()
            obs, reward, done, _, info, step_trajectory, reference, q_x, q_y = self.step(action, RETURN_DEBUG_INFORMATION=True)
            state_trajectory.append(step_trajectory)
            step_trajectory_as_array = np.transpose(np.array(step_trajectory))
            reference_trajectory.append(reference)
            q_x_trajectory.append(q_x)
            q_y_trajectory.append(q_y)
            print(f"Obs: {obs}, Reward: {reward}, Done: {done}, Info: {info}")
            x_data = step_trajectory_as_array[0, :]
            y_data = step_trajectory_as_array[1, :]
            x_ref = reference[0,:]
            y_ref = reference[1,:]

            color = colors[k % len(colors)]
            plt.plot(x_data, y_data, color=color, label=[
                'Quadcopter Trajectory; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                    q_x) + ', qy=' + str(q_y)])
            plt.plot(x_ref, y_ref, color=color, label=[
                'Quadcopter Reference; x_idx=' + ', a_idx=' + str(action) + ', qx=' + str(
                    q_x) + ', qy=' + str(q_y)], linestyle='--')
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('Quadcopter Trajectory')
        plt.legend()
        plt.grid(True)
        plt.show(block=False)

    def plot_references_generated_by_commands(self):
        plt.figure("References Generated by Commands")
        for i, command in enumerate(self.command_list):
            reference = np.zeros((12, self.mpc_params['J'] + 1), dtype=np.float32)
            reference_position_xy = np.zeros((2, self.mpc_params['J'] + 1), dtype=np.float32)
            reference_position_xy[:, 0] = self.system_state[:self.upper_state_dim].astype(np.float32)
            reference[:, 0] = np.concatenate((reference_position_xy[:, 0], self.mpc_params['r_underline']), axis=0)
            d = 0.95
            for j in range(self.mpc_params['J']):
                reference_position_xy[:, j + 1] = np.array([reference_position_xy[:, j][0] + d ** j * command['v_x'] * self.mpc_params['delta_t'],
                                                            reference_position_xy[:, j][1] + d ** j * command['v_y'] * self.mpc_params['delta_t']])
                reference[:, j + 1] = np.concatenate((reference_position_xy[:, j], self.mpc_params['r_underline']), axis=0)
            reference_position_xy = np.transpose(reference_position_xy)
            plt.plot(reference_position_xy[:, 0], reference_position_xy[:, 1], label=f'Command {i}: v_x={command["v_x"]}, v_y={command["v_y"]}')
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('References Generated by Commands')
        plt.grid(True)
        plt.show(block=False)
