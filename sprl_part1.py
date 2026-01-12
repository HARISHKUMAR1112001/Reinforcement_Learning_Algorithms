import numpy as np
import contextlib
import torch
import matplotlib.pyplot as plt
from collections import deque

# Configures numpy print options
@contextlib.contextmanager
def _printoptions(*args, **kwargs):
    original = np.get_printoptions()
    np.set_printoptions(*args, **kwargs)
    try:
        yield
    finally: 
        np.set_printoptions(**original)


class EnvironmentModel:
    def __init__(self, n_states, n_actions, seed=None):
        self.n_states = n_states
        self.n_actions = n_actions
        
        self.random_state = np.random.RandomState(seed)
        
    def p(self, next_state, state, action):
        raise NotImplementedError()
    
    def r(self, next_state, state, action):
        raise NotImplementedError()
        
    def draw(self, state, action):
        p = [self.p(ns, state, action) for ns in range(self.n_states)]
        next_state = self.random_state.choice(self.n_states, p=p)
        reward = self.r(next_state, state, action)
        
        return next_state, reward
    
class Environment(EnvironmentModel):
    def __init__(self, n_states, n_actions, max_steps, pi, seed=None):
        EnvironmentModel.__init__(self, n_states, n_actions, seed)
        
        self.max_steps = max_steps
        
        self.pi = pi
        if self.pi is None:
            self.pi = np.full(n_states, 1./n_states)
        
    def reset(self):
        self.n_steps = 0
        self.state = self.random_state.choice(self.n_states, p=self.pi)
        
        return self.state
        
    def step(self, action):
        if action < 0 or action >= self.n_actions:
            raise Exception('Invalid action.')
        
        self.n_steps += 1
        done = (self.n_steps >= self.max_steps)
        
        self.state, reward = self.draw(self.state, action)
        
        return self.state, reward, done
    
    def render(self, policy=None, value=None):
        raise NotImplementedError()


        
class FrozenLake(Environment):
    def __init__(self, lake, slip, max_steps, seed=None):
        """
        lake: A matrix that represents the lake. For example:
        lake =  [['&', '.', '.', '.'],
                ['.', '#', '.', '#'],
                ['.', '.', '.', '#'],
                ['#', '.', '.', '$']]
        slip: The probability that the agent will slip
        max_steps: The maximum number of time steps in an episode
        seed: A seed to control the random number generator (optional)
        """
        # start (&), frozen (.), hole (#), goal ($)
        self.lake = np.array(lake)
        self.lake_flat = self.lake.reshape(-1)
        
        self.slip = slip
        
        n_states = self.lake.size + 1
        n_actions = 4
        
        pi = np.zeros(n_states, dtype=float)
        pi[np.where(self.lake_flat == '&')[0]] = 1.0
        
        self.absorbing_state = n_states - 1
        
        self.probabilities = np.load('p.npy')
        self.goal_state = np.where(self.lake_flat == '$')[0][0]

        Environment.__init__(self, n_states, n_actions, max_steps, pi, seed=seed)
        
    def step(self, action):
        state, reward, done = Environment.step(self, action)
        
        done = (state == self.absorbing_state) or done
        
        return state, reward, done
        
    def p(self, next_state, state, action):
        # Absorbing state
        if state == self.absorbing_state:
            return 1.0 if next_state == self.absorbing_state else 0.0

        tile = self.lake_flat[state]

        # Hole or goal → absorbing
        if tile in ['#', '$']:
            return 1.0 if next_state == self.absorbing_state else 0.0

        n_rows, n_cols = self.lake.shape
        row, col = divmod(state, n_cols)

        # Actions: up, left, down, right
        directions = [(-1, 0), (0, -1), (1, 0), (0, 1)]

        def move(r, c, a):
            dr, dc = directions[a]
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols:
                return nr * n_cols + nc
            return r * n_cols + c  # hit wall

        intended = move(row, col, action)
        all_moves = [move(row, col, a) for a in range(4)]

        p = 0.0

        # Intended direction
        if next_state == intended:
            p += 1.0 - self.slip

        # Slip uniformly
        p += self.slip * (all_moves.count(next_state) / 4.0)

        return p

    
    def r(self, next_state, state, action):
        if next_state == self.goal_state:
            return 1.0
        else:
            return 0.0
   
    def render(self, policy=None, value=None):
        if policy is None:
            lake = np.array(self.lake_flat)
            
            if self.state < self.absorbing_state:
                lake[self.state] = '@'
                
            print(lake.reshape(self.lake.shape))
        else:
            # UTF-8 arrows look nicer, but cannot be used in LaTeX
            # https://www.w3schools.com/charsets/ref_utf_arrows.asp
            utf_actions = ['↑', '←', '↓', '→']
            actions = ['^', '<', 'v', '>']

            
            print('Lake:')
            print(self.lake)
        
            print('Policy:')
            policy = np.array([utf_actions[a] for a in policy[:-1]])
            print(policy.reshape(self.lake.shape))
            
            print('Value:')
            with _printoptions(precision=3, suppress=True):
                print(value[:-1].reshape(self.lake.shape))


def play(env):
    actions = ['w', 'a', 's', 'd']
    
    state = env.reset()
    env.render()
    
    done = False
    while not done:
        c = input('\nMove: ')
        if c not in actions:
            raise Exception('Invalid action')
        
        state, r, done = env.step(actions.index(c))
        
        env.render()
        print('Reward: {0}.'.format(r))
        

def policy_evaluation(env, policy, gamma, theta, max_iterations):
    value = np.zeros(env.n_states, dtype=float)

    for i in range(max_iterations):
        delta = 0
        for state in range(env.n_states):
            v = value[state]
            a = policy[state]

            # sum_{s'} P(s'|s,a) * [R(s'|s,a) + gamma * V(s')]
            new_v = 0
            for next_state in range(env.n_states):
                prob = env.p(next_state, state, a)
                if prob > 0:
                    reward = env.r(next_state, state, a)
                    new_v += prob * (reward + gamma * value[next_state])
                        
            value[state] = new_v
            delta = max(delta, abs(v - value[state]))

        if delta < theta:
            break
        
    return value
    
def policy_improvement(env, value, gamma):
    policy = np.zeros(env.n_states, dtype=int)
    
    for state in range(env.n_states):
        q_values = np.zeros(env.n_actions)

        for action in range (env.n_actions):
            for next_state in range(env.n_states):
                prob = env.p(next_state, state, action)
                if prob > 0:
                    reward = env.r(next_state, state, action)
                    q_values[action] += prob * (reward + gamma * value[next_state])
        
        # policy is the action that maximizes the q_value
        policy[state] = np.argmax(q_values)

    return policy
    
def policy_iteration(env, gamma, theta, max_iterations, policy=None):
    if policy is None:
        policy = np.zeros(env.n_states, dtype=int)
    else:
        policy = np.array(policy, dtype=int)
    iterations = 0


    for _ in range(max_iterations):
        value = policy_evaluation(env, policy, gamma, theta, max_iterations)
        new_policy = policy_improvement(env, value, gamma)

        iterations += 1 

        if np.array_equal(policy, new_policy):
            break

        policy = new_policy
        
    return policy, value, iterations
    
def value_iteration(env, gamma, theta, max_iterations, value=None):
    if value is None:
        value = np.zeros(env.n_states)
    else:
        value = np.array(value, dtype=float)
    
    policy = np.zeros(env.n_states, dtype=int)
    iterations = 0
    
    for _ in range(max_iterations):
        delta = 0
        for state in range(env.n_states):
            v = value[state]

            q_values = np.zeros(env.n_actions)

            for action in range(env.n_actions):
                for next_state in range(env.n_states):
                    prob = env.p(next_state, state, action)
                    if prob > 0:
                        reward = env.r(next_state, state, action)
                        q_values[action] += prob * (reward + gamma * value[next_state])

            value[state] = np.max(q_values)
            delta = max(delta, abs(v - value[state]))

        iterations += 1

        if delta < theta:
            break

    policy = policy_improvement(env, value, gamma)
    return policy, value, iterations

def sarsa(env, max_episodes, eta, gamma, epsilon, seed=None):
    returns = []
    random_state = np.random.RandomState(seed)
    
    eta = np.linspace(eta, 0, max_episodes)
    epsilon = np.linspace(epsilon, 0, max_episodes)
    q = np.zeros((env.n_states, env.n_actions))
    
    for i in range(max_episodes):
        s = env.reset()
        episode_return = 0.0
        discount = 1.0

        # TODO:
        if random_state.rand() < epsilon[i]:
            a = random_state.choice(env.n_actions)
        else:
            qmax = max(q[s])
            best = [action for action in range(env.n_actions) if np.allclose(qmax, q[s, action])]
            a = random_state.choice(best)

        done = False
        while not done:
            next_s, r, done = env.step(a)
            episode_return += discount * r
            discount *= gamma

            if random_state.rand() < epsilon[i]:
                next_a = random_state.choice(env.n_actions)
            else:
                qmax = max(q[next_s])
                best = [action for action in range(env.n_actions) if np.allclose(qmax, q[next_s, action])]
                next_a = random_state.choice(best)

            q[s,a] = q[s,a] + eta[i] * (r + gamma * q[next_s, next_a] - q[s,a])

            s = next_s
            a = next_a
        returns.append(episode_return)
    policy = q.argmax(axis=1)
    value = q.max(axis=1)

    return policy, value, returns
    
def q_learning(env, max_episodes, eta, gamma, epsilon, seed=None):
    returns = []
    random_state = np.random.RandomState(seed)
    
    eta = np.linspace(eta, 0, max_episodes)
    epsilon = np.linspace(epsilon, 0, max_episodes)
    
    q = np.zeros((env.n_states, env.n_actions))
    
    for i in range(max_episodes):
        s = env.reset()
        # TODO:

        episode_return = 0.0
        discount = 1.0

        done = False
        while not done:

            if random_state.rand() < epsilon[i]:
                a = random_state.choice(env.n_actions)
            else:
                qmax = max(q[s])
                best = [action for action in range(env.n_actions) if np.allclose(qmax, q[s, action])]
                a = random_state.choice(best)

            next_s, r, done = env.step(a)

            episode_return += discount * r
            discount *= gamma

            q[s,a] = q[s,a] + eta[i] * (r + gamma * np.max(q[next_s]) - q[s,a])

            s = next_s#

        returns.append(episode_return)

    policy = q.argmax(axis=1)
    value = q.max(axis=1)

    return policy, value, returns

class LinearWrapper:
    def __init__(self, env):
        self.env = env
        
        self.n_actions = self.env.n_actions
        self.n_states = self.env.n_states
        self.n_features = self.n_actions * self.n_states
        
    def encode_state(self, s):
        features = np.zeros((self.n_actions, self.n_features))
        for a in range(self.n_actions):
            i = np.ravel_multi_index((s, a), (self.n_states, self.n_actions))
            features[a, i] = 1.0
          
        return features
    
    def decode_policy(self, theta):
        policy = np.zeros(self.env.n_states, dtype=int)
        value = np.zeros(self.env.n_states)
        
        for s in range(self.n_states):
            features = self.encode_state(s)
            q = features.dot(theta)
            
            policy[s] = np.argmax(q)
            value[s] = np.max(q)
        
        return policy, value
        
    def reset(self):
        return self.encode_state(self.env.reset())
    
    def step(self, action):
        state, reward, done = self.env.step(action)
        
        return self.encode_state(state), reward, done
    
    def render(self, policy=None, value=None):
        self.env.render(policy, value)
        
def linear_sarsa(env, max_episodes, eta, gamma, epsilon, seed=None):
    random_state = np.random.RandomState(seed)
    
    eta = np.linspace(eta, 0, max_episodes)
    epsilon = np.linspace(epsilon, 0, max_episodes)
    
    theta = np.zeros(env.n_features)

    returns = []
    
    for i in range(max_episodes):
        features = env.reset()  # Returns feature vector for initial state

        episode_return = 0.0
        discount = 1.0

        q = features.dot(theta)  # Q-values for all actions in current state
        
        # Choose initial action using epsilon-greedy
        if random_state.rand() < epsilon[i]:
            a = random_state.choice(env.n_actions)
        else:
            qmax = max(q)
            best = [action for action in range(env.n_actions) if np.allclose(qmax, q[action])]
            a = random_state.choice(best)
        
        done = False
        while not done:
            # Take action, observe next state and reward
            next_features, r, done = env.step(a)
            
            episode_return += discount * r
            discount *= gamma

            # Compute Q-values for next state
            next_q = next_features.dot(theta)
            
            # Choose next action using epsilon-greedy
            if random_state.rand() < epsilon[i]:
                next_a = random_state.choice(env.n_actions)
            else:
                qmax = max(next_q)
                best = [action for action in range(env.n_actions) if np.allclose(qmax, next_q[action])]
                next_a = random_state.choice(best)
            
            # SARSA update: θ ← θ + η * [r + γ * Q(s',a') - Q(s,a)] * φ(s,a)
            td_error = r + gamma * next_q[next_a] - q[a]
            theta += eta[i] * td_error * features[a]
            
            # Move to next state
            features = next_features
            q = next_q
            a = next_a

        returns.append(episode_return)

    return theta, returns
    
def linear_q_learning(env, max_episodes, eta, gamma, epsilon, seed=None):
    random_state = np.random.RandomState(seed)
    
    eta = np.linspace(eta, 0, max_episodes)
    epsilon = np.linspace(epsilon, 0, max_episodes)
    
    theta = np.zeros(env.n_features)
    
    returns = []

    for i in range(max_episodes):
        features = env.reset()
        
        episode_return = 0.0
        discount = 1.0

        # TODO:
        done = False
        while not done:
            q = features.dot(theta)

            if random_state.rand() < epsilon[i]:
                a = random_state.choice(env.n_actions)
            else:
                qmax = max(q)
                best = [action for action in range(env.n_actions) if np.allclose(qmax, q[action])]
                a = random_state.choice(best)

            next_features, r, done = env.step(a)

            episode_return += discount * r
            discount *= gamma

            next_q = next_features.dot(theta)

            td_error = r + gamma * np.max(next_q) - q[a]
            theta += eta[i] * td_error * features[a]

            features = next_features 

        returns.append(episode_return) 

    return theta, returns    

class FrozenLakeImageWrapper:
    def __init__(self, env):
        self.env = env

        lake = self.env.lake

        self.n_actions = self.env.n_actions
        self.state_shape = (4, lake.shape[0], lake.shape[1])

        lake_image = [(lake == c).astype(float) for c in ['&', '#', '$']]

        self.state_image = {self.env.absorbing_state: np.stack([np.zeros(lake.shape)] + lake_image)}
        for state in range(lake.size):
            # TODO: 
            position = np.zeros(lake.shape)
            position[np.unravel_index(state, lake.shape)] = 1.0

            self.state_image[state] = np.stack([position] + lake_image)

    def encode_state(self, state):
        return self.state_image[state]

    def decode_policy(self, dqn):
        states = np.array([self.encode_state(s) for s in range(self.env.n_states)])
        q = dqn(states).detach().numpy()  # torch.no_grad omitted to avoid import

        policy = q.argmax(axis=1)
        value = q.max(axis=1)

        return policy, value

    def reset(self):
        return self.encode_state(self.env.reset())

    def step(self, action):
        state, reward, done = self.env.step(action)

        return self.encode_state(state), reward, done

    def render(self, policy=None, value=None):
        self.env.render(policy, value)
        
        
class DeepQNetwork(torch.nn.Module):
    def __init__(self, env, learning_rate, kernel_size, conv_out_channels, 
                 fc_out_features, seed):
        torch.nn.Module.__init__(self)
        torch.manual_seed(seed)

        self.conv_layer = torch.nn.Conv2d(in_channels=env.state_shape[0], 
                                          out_channels=conv_out_channels,
                                          kernel_size=kernel_size, stride=1)

        h = env.state_shape[1] - kernel_size + 1
        w = env.state_shape[2] - kernel_size + 1

        self.fc_layer = torch.nn.Linear(in_features=h * w * conv_out_channels, 
                                        out_features=fc_out_features)
        self.output_layer = torch.nn.Linear(in_features=fc_out_features, 
                                            out_features=env.n_actions)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x):
        x = torch.tensor(x, dtype=torch.float)
        
        # TODO: 
        x = torch.nn.functional.relu(self.conv_layer(x))

        x = x.view(x.size(0), -1)

        x = torch.nn.functional.relu(self.fc_layer(x))

        x = self.output_layer(x)

        return x
    

    def train_step(self, transitions, gamma, tdqn):
        states = np.array([t[0] for t in transitions], dtype=np.float32)
        actions = np.array([t[1] for t in transitions], dtype=np.int64)
        rewards = np.array([t[2] for t in transitions], dtype=np.float32)
        next_states = np.array([t[3] for t in transitions], dtype=np.float32)
        dones = np.array([t[4] for t in transitions], dtype=np.float32)  # 0.0 or 1.0

        # Q(s,a)
        q_all = self(states)  # float32
        actions_t = torch.tensor(actions, dtype=torch.int64).view(-1, 1)
        q = q_all.gather(1, actions_t).squeeze(1)  # shape: [batch]

        with torch.no_grad():
            next_q = tdqn(next_states).max(dim=1)[0]  # float32
            dones_t = torch.tensor(dones, dtype=torch.float32)  # float32
            next_q = next_q * (1.0 - dones_t)

        target = torch.tensor(rewards, dtype=torch.float32) + gamma * next_q  # float32

        loss = torch.nn.functional.mse_loss(q, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
        
        
class ReplayBuffer:
    def __init__(self, buffer_size, random_state):
        self.buffer = deque(maxlen=buffer_size)
        self.random_state = random_state

    def __len__(self):
        return len(self.buffer)

    def append(self, transition):
        self.buffer.append(transition)

    def draw(self, batch_size):
        # TODO:
        indices = self.random_state.choice(len(self.buffer), size=batch_size, replace=False)
        return [self.buffer[i] for i in indices]
        
        
def deep_q_network_learning(env, max_episodes, learning_rate, gamma, epsilon, batch_size, target_update_frequency, buffer_size, kernel_size, conv_out_channels, fc_out_features, seed):
    random_state = np.random.RandomState(seed)
    replay_buffer = ReplayBuffer(buffer_size, random_state)

    dqn = DeepQNetwork(env, learning_rate, kernel_size, conv_out_channels, fc_out_features, seed=seed)
    tdqn = DeepQNetwork(env, learning_rate, kernel_size, conv_out_channels, fc_out_features, seed=seed)

    epsilon = np.linspace(epsilon, 0, max_episodes)

    returns = []

    for i in range(max_episodes):
        state = env.reset()

        episode_return = 0.0
        discount = 1.0

        done = False
        while not done:
            if random_state.rand() < epsilon[i]:
                action = random_state.choice(env.n_actions)
            else:
                with torch.no_grad():
                    q = dqn(np.array([state]))[0].numpy()

                qmax = max(q)
                best = [a for a in range(env.n_actions) if np.allclose(qmax, q[a])]
                action = random_state.choice(best)

            next_state, reward, done = env.step(action)

            episode_return += discount * reward
            discount *= gamma
            
            replay_buffer.append((state, action, reward, next_state, done))

            state = next_state

            if len(replay_buffer) >= batch_size:
                transitions = replay_buffer.draw(batch_size)
                dqn.train_step(transitions, gamma, tdqn)

        if (i % target_update_frequency) == 0:
            tdqn.load_state_dict(dqn.state_dict())

        returns.append(episode_return)

    return dqn, returns

def plot_returns(returns, title):
    returns = np.array(returns)
    moving_avg = np.convolve(returns, np.ones(20)/20, mode='valid')
    plt.figure()
    plt.plot(moving_avg)
    plt.xlabel("Episode")
    plt.ylabel("Moving Average Return")
    plt.title(title)
    plt.show()

def main():
    seed = 0
    
    # # Big lake
    # lake = [['&', '.', '.', '.', '.', '.', '.', '.'],
    #         ['.', '.', '.', '.', '.', '.', '.', '.'],
    #         ['.', '.', '.', '#', '.', '.', '.', '.'],
    #         ['.', '.', '.', '.', '.', '#', '.', '.'],
    #         ['.', '.', '.', '#', '.', '.', '.', '.'],
    #         ['.', '#', '#', '.', '.', '.', '#', '.'],
    #         ['.', '#', '.', '.', '#', '.', '#', '.'],
    #         ['.', '.', '.', '#', '.', '.', '.', '$']]
    
    # Small lake
    lake = [['&', '.', '.', '.'],
            ['.', '#', '.', '#'],
            ['.', '.', '.', '#'],
            ['#', '.', '.', '$']]

    env = FrozenLake(lake, slip=0.1, max_steps=(len(lake) * len(lake[0])), seed=seed)
    gamma = 0.9
    
    print('# Model-based algorithms')

    print('')

    print('## Policy iteration')
    policy, value, iterations = policy_iteration(env, gamma, theta=0.001, max_iterations=100)
    env.render(policy, value)
    print(iterations)
    print('')

    print('## Value iteration')
    policy, value, iterationsV = value_iteration(env, gamma, theta=0.001, max_iterations=100)
    env.render(policy, value)
    print(iterationsV)

    print('')

    print('# Model-free algorithms')
    max_episodes = 4000

    print('')

    print('## Sarsa')
    policy, value, returnsS = sarsa(env, max_episodes=750, eta=1.0, gamma=gamma, epsilon=0.8, seed=seed)
    env.render(policy, value)
    plot_returns(returnsS, "SARSA")

    print('')

    print('## Q-learning')
    policy, value, returnsQ = q_learning(env, max_episodes=1250, eta=0.5, gamma=gamma, epsilon=0.5, seed=seed)
    env.render(policy, value)
    plot_returns(returnsQ, "Q-learning")

    print('')

    linear_env = LinearWrapper(env)

    print('## Linear Sarsa')

    parameters, returns_linearS = linear_sarsa(linear_env, max_episodes, eta=0.5, gamma=gamma, epsilon=0.5, seed=seed)
    policy, value = linear_env.decode_policy(parameters)
    linear_env.render(policy, value)
    plot_returns(returns_linearS, "Linear SARSA")

    print('')

    print('## Linear Q-learning')

    parameters, returns_linearQ = linear_q_learning(linear_env, max_episodes=max_episodes, eta=0.5, gamma=gamma, epsilon=0.5, seed=seed)
    policy, value = linear_env.decode_policy(parameters)
    linear_env.render(policy, value)
    plot_returns(returns_linearQ, "Linear Q-learning")

    print('')

    image_env = FrozenLakeImageWrapper(env)

    print('## Deep Q-network learning')

    dqn, returns_deepQ = deep_q_network_learning(image_env, max_episodes, learning_rate=0.001, gamma=gamma,  epsilon=0.2, batch_size=32,
                                  target_update_frequency=4, buffer_size=256, kernel_size=3, conv_out_channels=4,
                                  fc_out_features=8, seed=4)
    policy, value = image_env.decode_policy(dqn)
    image_env.render(policy, value)
    plot_returns(returns_deepQ, "Deep Q-network learning")

main()


# import pandas as pd

# def grid_search_sarsa_qlearning_visual(env, gamma, seed=0):
#     """
#     Grid search with visual output of lake, policy, and value for each configuration
#     """
#     #Optimal policy from Policy Iteration
#     print("=" * 100)
#     print("OPTIMAL POLICY (from Policy Iteration) - BASELINE")
#     print("=" * 100)
#     optimalP, optimalV, _ = policy_iteration(env, gamma, theta=0.001, max_iterations=100)
#     env.render(optimalP, optimalV)
#     print("\n")

#     #Grid
#     etas = [0.1, 0.3, 0.5, 0.7, 1.0]
#     epsilons = [0.1, 0.3, 0.5, 0.8, 1.0]
#     episodes = [250, 300, 350, 400, 450, 500, 750, 1000, 1250, 1500]#, 2000, 3000, 4000]

#     results = []

#     print("=" * 100)
#     print("Starting Grid Search with Visual Output...")
#     print("=" * 100)

#     config_num = 0
#     total_configs = len(etas) * len(epsilons) * len(episodes)

#     #Grid Search
#     for eta in etas:
#         for epsilon in epsilons:
#             for max_episodes in episodes:
#                 config_num += 1
#                 print("\n" + "=" * 100)
#                 print(f"CONFIGURATION {config_num}/{total_configs}")
#                 print(f"eta={eta}, epsilon={epsilon}, episodes={max_episodes}")
#                 print("=" * 100)

#                 #Create fresh environments with the same seed
#                 env_sarsa = FrozenLake(env.lake.tolist(), slip=env.slip, max_steps=env.max_steps, seed=seed)
#                 env_q = FrozenLake(env.lake.tolist(), slip=env.slip, max_steps=env.max_steps, seed=seed)

#                 #Testing SARSA
#                 print("\n### SARSA ###")
#                 policyS, valueS, _ = sarsa(env_sarsa, max_episodes, eta, gamma, epsilon, seed)
#                 env_sarsa.render(policyS, valueS)
#                 value_error_S = np.mean(np.abs(optimalV - valueS))
#                 max_error_S = np.max(np.abs(optimalV - valueS))
#                 print(f"Avg Error: {value_error_S:.4f}, Max Error: {max_error_S:.4f}")
                
#                 #Testing Q-Learning
#                 print("\n### Q-LEARNING ###")
#                 policyQ, valueQ, _ = q_learning(env_q, max_episodes, eta, gamma, epsilon, seed)
#                 env_q.render(policyQ, valueQ)
#                 value_error_Q = np.mean(np.abs(optimalV - valueQ))
#                 max_error_Q = np.max(np.abs(optimalV - valueQ))
#                 print(f"Avg Error: {value_error_Q:.4f}, Max Error: {max_error_Q:.4f}")

#                 #Store result for summary
#                 results.append({
#                     "eta": eta,
#                     "epsilon": epsilon,
#                     "episodes": max_episodes,
#                     "sarsa_avg_error": value_error_S,
#                     "sarsa_max_error": max_error_S,
#                     "qlearn_avg_error": value_error_Q,
#                     "qlearn_max_error": max_error_Q,
#                 })

#     print("\n" + "=" * 100)
#     print("Grid Search Complete!")
#     print("=" * 100)
    
#     #Convert to DataFrame for summary
#     df = pd.DataFrame(results)
    
#     #Find best configurations
#     print("\n" + "=" * 100)
#     print("SUMMARY: BEST CONFIGURATIONS")
#     print("=" * 100)
    
#     #Best SARSA
#     best_sarsa = df.loc[df['sarsa_avg_error'].idxmin()]
#     print(f"\nBest SARSA:")
#     print(f"  eta={best_sarsa['eta']}, epsilon={best_sarsa['epsilon']}, episodes={int(best_sarsa['episodes'])}")
#     print(f"  Avg Error: {best_sarsa['sarsa_avg_error']:.4f}, Max Error: {best_sarsa['sarsa_max_error']:.4f}")
    
#     #Best Q-learning
#     best_qlearn = df.loc[df['qlearn_avg_error'].idxmin()]
#     print(f"\nBest Q-learning:")
#     print(f"  eta={best_qlearn['eta']}, epsilon={best_qlearn['epsilon']}, episodes={int(best_qlearn['episodes'])}")
#     print(f"  Avg Error: {best_qlearn['qlearn_avg_error']:.4f}, Max Error: {best_qlearn['qlearn_max_error']:.4f}")
    
#     return df

# def main():
#     seed = 0

#     #Small lake
#     lake = [['&', '.', '.', '.'],
#             ['.', '#', '.', '#'],
#             ['.', '.', '.', '#'],
#             ['#', '.', '.', '$']]

#     env = FrozenLake(lake, slip=0.1, max_steps=(len(lake) * len(lake[0])), seed=seed)
#     gamma = 0.9
    
#     #Run grid search with visual output
#     df = grid_search_sarsa_qlearning_visual(env, gamma, seed)

# main()




# def grid_search_big_lake(env, gamma, seed=0):
#     """
#     Grid search for BIG Frozen Lake with visual output.
#     """
#     #Optimal policy from Policy Iteration
#     print("=" * 100)
#     print("OPTIMAL POLICY (from Policy Iteration) - BASELINE")
#     print("=" * 100)
#     optimalP, optimalV, _ = policy_iteration(env, gamma, theta=0.001, max_iterations=100)
#     env.render(optimalP, optimalV)
#     print("\n")
    
#     etas = [0.5, 0.7, 1.0]
#     epsilons = [0.5, 0.8, 1.0]
#     episodes = [50000]

#     results = []

#     print("=" * 100)
#     print("BIG LAKE GRID SEARCH")
#     print("=" * 100)

#     config = 0
#     total = len(etas) * len(epsilons) * len(episodes)

#     for eta in etas:
#         for epsilon in epsilons:
#             for max_episodes in episodes:
#                 config += 1
#                 print("\n" + "=" * 100)
#                 print(f"CONFIGURATION {config}/{total}")
#                 print(f"eta={eta}, epsilon={epsilon}, episodes={max_episodes}")
#                 print("=" * 100)

#                 # Fresh environments
#                 env_sarsa = FrozenLake(env.lake.tolist(), slip=env.slip, max_steps=env.max_steps, seed=seed)
#                 env_q = FrozenLake(env.lake.tolist(), slip=env.slip, max_steps=env.max_steps, seed=seed)

#                 # SARSA
#                 print("\n### SARSA ###")
#                 policyS, valueS, returns_sarsa = sarsa(env_sarsa, max_episodes=max_episodes, eta=eta, gamma=gamma, epsilon=epsilon, seed=seed)
#                 env_sarsa.render(policyS, valueS)
#                 sarsa_final_return = np.mean(returns_sarsa[-100:])
#                 print(f"Avg return (last 100): {sarsa_final_return:.3f}")

#                 # Q-learning
#                 print("\n### Q-LEARNING ###")
#                 policyQ, valueQ, returns_q = q_learning(env_q, max_episodes=max_episodes, eta=eta, gamma=gamma, epsilon=epsilon, seed=seed)
#                 env_q.render(policyQ, valueQ)
#                 q_final_return = np.mean(returns_q[-100:])
#                 print(f"Avg return (last 100): {q_final_return:.3f}")

#                 results.append({
#                     "eta": eta,
#                     "epsilon": epsilon,
#                     "episodes": max_episodes,
#                     "sarsa_final_return": sarsa_final_return,
#                     "qlearning_final_return": q_final_return
#                 })

#     df = pd.DataFrame(results)

#     print("\n" + "=" * 100)
#     print("GRID SEARCH COMPLETE!")
#     print("=" * 100)
    
#     print("\n" + "=" * 100)
#     print("SUMMARY: BEST CONFIGURATIONS (BIG LAKE)")
#     print("=" * 100)

#     best_sarsa = df.loc[df["sarsa_final_return"].idxmax()]
#     print(f"\nBest SARSA:")
#     print(f"  eta={best_sarsa['eta']}, epsilon={best_sarsa['epsilon']}, episodes={int(best_sarsa['episodes'])}")
#     print(f"  Avg return (last 100): {best_sarsa['sarsa_final_return']:.3f}")

#     best_q = df.loc[df["qlearning_final_return"].idxmax()]
#     print(f"\nBest Q-learning:")
#     print(f"  eta={best_q['eta']}, epsilon={best_q['epsilon']}, episodes={int(best_q['episodes'])}")
#     print(f"  Avg return (last 100): {best_q['qlearning_final_return']:.3f}")

#     return df

# # Big lake definition
# lake = [['&', '.', '.', '.', '.', '.', '.', '.'],
#             ['.', '.', '.', '.', '.', '.', '.', '.'],
#             ['.', '.', '.', '#', '.', '.', '.', '.'],
#             ['.', '.', '.', '.', '.', '#', '.', '.'],
#             ['.', '.', '.', '#', '.', '.', '.', '.'],
#             ['.', '#', '#', '.', '.', '.', '#', '.'],
#             ['.', '#', '.', '.', '#', '.', '#', '.'],
#             ['.', '.', '.', '#', '.', '.', '.', '$']]

# env_big = FrozenLake(lake, slip=0.1, max_steps=(len(lake) * len(lake[0])), seed=0)
# gamma = 0.9

# df_big = grid_search_big_lake(env_big, gamma)