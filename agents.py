# Copyright (c) 2023 Huazhong University of Science and Technology
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 2 as
# published by the Free Software Foundation;
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
#
# Author: Muyuan Shen <muyuan_shen@hust.edu.cn>


import torch
import numpy as np
import torch.nn as nn
import random


class net(nn.Module):
    def __init__(self):
        super(net, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 4),
        )

    def forward(self, x):
        return self.layers(x)


class DQN(object):
    def __init__(self):
        self.eval_net = net()
        self.target_net = net()
        self.learn_step = 0
        self.batchsize = 32
        self.observer_shape = 5
        self.target_replace = 100
        self.memory_counter = 0
        self.memory_capacity = 2000
        self.memory = np.zeros((2000, 2 * 5 + 2))  # s, a, r, s'
        self.optimizer = torch.optim.Adam(
            self.eval_net.parameters(), lr=0.0001)
        self.loss_func = nn.MSELoss()

    def choose_action(self, x):
        x = torch.Tensor(x)
        if np.random.uniform() > 0.99 ** self.memory_counter:  # choose best
            action = self.eval_net.forward(x)
            action = torch.argmax(action, 0).numpy()
        else:  # explore
            action = np.random.randint(0, 4)
        return action

    def store_transition(self, s, a, r, s_):
        index = self.memory_counter % self.memory_capacity
        self.memory[index, :] = np.hstack((s, [a, r], s_))
        self.memory_counter += 1

    def learn(self, ):
        self.learn_step += 1
        if self.learn_step % self.target_replace == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        sample_list = np.random.choice(self.memory_capacity, self.batchsize)
        # choose a mini batch
        sample = self.memory[sample_list, :]
        s = torch.Tensor(sample[:, :self.observer_shape])
        a = torch.LongTensor(
            sample[:, self.observer_shape:self.observer_shape + 1])
        r = torch.Tensor(
            sample[:, self.observer_shape + 1:self.observer_shape + 2])
        s_ = torch.Tensor(sample[:, self.observer_shape + 2:])
        q_eval = self.eval_net(s).gather(1, a)
        q_next = self.target_net(s_).detach()
        q_target = r + 0.8 * q_next.max(1, True)[0].data

        loss = self.loss_func(q_eval, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class TcpNewRenoAgent:

    def __init__(self):
        self.new_cWnd = 0
        self.new_ssThresh = 0
        pass

    def get_action(self, obs, reward, done, info):
        # current ssThreshold
        ssThresh = obs[4]
        # current contention window size
        cWnd = obs[5]
        # segment size
        segmentSize = obs[6]
        # number of acked segments
        segmentsAcked = obs[9]
        # estimated bytes in flight
        bytesInFlight = obs[7]

        self.new_cWnd = 1
        if cWnd < ssThresh:
            # slow start
            if segmentsAcked >= 1:
                self.new_cWnd = cWnd + segmentSize
        if cWnd >= ssThresh:
            # congestion avoidance
            if segmentsAcked > 0:
                adder = 1.0 * (segmentSize * segmentSize) / cWnd
                adder = int(max(1.0, adder))
                self.new_cWnd = cWnd + adder

        self.new_ssThresh = int(max(2 * segmentSize, bytesInFlight / 2))
        return [self.new_ssThresh, self.new_cWnd]


class TcpDeepQAgent:

    def __init__(self):
        self.dqn = DQN()
        self.new_cWnd = None
        self.new_ssThresh = None
        self.s = None
        self.a = None
        self.r = None
        self.s_ = None  # next state

    def get_action(self, obs, reward, done, info):
        # current ssThreshold
        ssThresh = obs[4]
        # current contention window size
        cWnd = obs[5]
        # segment size
        segmentSize = obs[6]
        # number of acked segments
        segmentsAcked = obs[9]
        # estimated bytes in flight
        bytesInFlight = obs[7]

        # update DQN
        self.s = self.s_
        self.s_ = [ssThresh, cWnd, segmentsAcked, segmentSize, bytesInFlight]
        if self.s is not None:  # not first time
            self.r = segmentsAcked - bytesInFlight - cWnd
            self.dqn.store_transition(self.s, self.a, self.r, self.s_)
            if self.dqn.memory_counter > self.dqn.memory_capacity:
                self.dqn.learn()

        # choose action
        self.a = self.dqn.choose_action(self.s_)
        if self.a & 1:
            self.new_cWnd = cWnd + segmentSize
        else:
            if cWnd > 0:
                self.new_cWnd = cWnd + int(max(1, (segmentSize * segmentSize) / cWnd))
        if self.a < 3:
            self.new_ssThresh = 2 * segmentSize
        else:
            self.new_ssThresh = int(bytesInFlight / 2)

        return [self.new_ssThresh, self.new_cWnd]


class TcpQAgent:

    def discretize(self, metric, minval, maxval):
        metric = max(metric, minval)
        metric = min(metric, maxval)
        return int((metric - minval) * (self.discrete_level - 1) / (maxval - minval))

    def __init__(self):
        self.update_times = 0
        self.learning_rate = None
        self.discount_rate = 0.5
        self.discrete_level = 15
        self.epsilon = 0.1  # exploration rate
        self.state_size = 3
        self.action_size = 1
        self.action_num = 4
        self.actions = np.arange(self.action_num, dtype=int)
        self.q_table = np.zeros((*((self.discrete_level, ) * self.state_size), self.action_num))
        # print(self.q_table.shape)
        self.new_cWnd = None
        self.new_ssThresh = None
        self.s = None
        self.a = np.zeros(self.action_size, dtype=int)
        self.r = None
        self.s_ = None  # next state

    def get_action(self, obs, reward, done, info):
        # current ssThreshold
        # ssThresh = obs[4]
        # current contention window size
        cWnd = obs[5]
        # segment size
        segmentSize = obs[6]
        # number of acked segments
        segmentsAcked = obs[9]
        # estimated bytes in flight
        bytesInFlight = obs[7]

        cWnd_d = self.discretize(cWnd, 0., 50000.)
        segmentsAcked_d = self.discretize(segmentsAcked, 0., 64.)
        bytesInFlight_d = self.discretize(bytesInFlight, 0., 1000000.)

        self.s = self.s_
        self.s_ = [cWnd_d, segmentsAcked_d, bytesInFlight_d]
        if self.s:  # not first time
            # update Q-table
            self.learning_rate = 0.3 * (0.995 ** (self.update_times // 10))
            self.r = segmentsAcked - bytesInFlight - cWnd
            self.q_table[tuple(self.s)][tuple(self.a)] = (
                    (1 - self.learning_rate) * self.q_table[tuple(self.s)][tuple(self.a)] +
                    self.learning_rate * (self.r + self.discount_rate * np.max(self.q_table[tuple(self.s_)]))
            )
            self.update_times += 1

        # epsilon-greedy
        if random.uniform(0, 1) < 0.1:
            self.a[0] = np.random.choice(self.actions)
        else:
            self.a[0] = np.argmax(self.q_table[tuple(self.s_)])

        # map action to cwnd and ssthresh
        if self.a[0] & 1:
            self.new_cWnd = cWnd + segmentSize
        else:
            if cWnd > 0:
                self.new_cWnd = cWnd + int(max(1, (segmentSize * segmentSize) / cWnd))
        if self.a[0] < 3:
            self.new_ssThresh = 2 * segmentSize
        else:
            self.new_ssThresh = int(bytesInFlight / 2)

        return [self.new_ssThresh, self.new_cWnd]
class TcpPPOAgent:

    class _ActorCritic(nn.Module):
        def __init__(self, obs_dim=5, act_dim=4, hidden=128):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden),  nn.Tanh(),
            )
            self.actor  = nn.Linear(hidden, act_dim)
            self.critic = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.shared(x)
            return self.actor(h), self.critic(h)

    def __init__(self, lr=5e-5, gamma=0.97, clip_eps=0.15,
                 update_interval=256, epochs=10, save_path="ppo_tcp.pt"):
        self.gamma            = gamma
        self.clip_eps         = clip_eps
        self.update_interval  = update_interval
        self.epochs           = epochs
        self.save_path        = save_path
        self.net       = self._ActorCritic()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.states, self.actions    = [], []
        self.rewards, self.log_probs = [], []
        self.values,  self.dones     = [], []
        self.step         = 0
        self.total_reward = 0.0
        self.losses       = []
        self.prev_state   = None
        self.prev_action  = None
        self.prev_logprob = None
        self.prev_value   = None
        self.new_cWnd     = None
        self.new_ssThresh = None
        self._load()

    def get_action(self, obs, reward, done, info):
        ssThresh      = obs[4]
        cWnd          = obs[5]
        segmentSize   = obs[6]
        segmentsAcked = obs[9]
        bytesInFlight = obs[7]
        state = np.array([
            ssThresh      / 1e6,
            cWnd          / 1e6,
            segmentsAcked / 100.0,
            segmentSize   / 1500.0,
            bytesInFlight / 1e6,
        ], dtype=np.float32)
        if self.prev_state is not None:
            tp = segmentsAcked / 64.0
            penalty = min(bytesInFlight / max(cWnd, 1), 10.0) / 10.0
            r = float(np.clip(tp - 0.1 * penalty, -1.0, 1.0))
            self.rewards.append(r)
            self.dones.append(float(done))
            self.total_reward += r
        with torch.no_grad():
            logits, value = self.net(torch.FloatTensor(state))
            dist    = torch.distributions.Categorical(logits=logits)
            action  = dist.sample()
            logprob = dist.log_prob(action)
        if self.prev_state is not None:
            self.states.append(self.prev_state)
            self.actions.append(self.prev_action)
            self.log_probs.append(self.prev_logprob)
            self.values.append(self.prev_value)
        self.prev_state   = state
        self.prev_action  = action.item()
        self.prev_logprob = logprob.item()
        self.prev_value   = value.item()
        if len(self.states) >= self.update_interval:
            self._update(next_value=value.item())
            #self.new_ssThresh = 2 * segmentSizee(next_value=value.item())
        self.step += 1
        a = action.item()
        if a & 1:
            self.new_cWnd = cWnd + segmentSize
        else:
            self.new_cWnd = cWnd + int(max(1, (segmentSize * segmentSize) / max(cWnd, 1)))
        if a < 2:
            self.new_ssThresh = 2 * segmentSize
        else:
            self.new_ssThresh = int(bytesInFlight / 2)
        return [self.new_ssThresh, self.new_cWnd]

    def _update(self, next_value):
        returns, R = [], next_value
        for r, d in zip(reversed(self.rewards), reversed(self.dones)):
            R = r + self.gamma * R * (1.0 - d)
            returns.insert(0, R)
        states    = torch.FloatTensor(np.array(self.states))
        actions   = torch.LongTensor(self.actions)
        old_lp    = torch.FloatTensor(self.log_probs)
        returns_t = torch.FloatTensor(returns)
        values_t  = torch.FloatTensor(self.values)
        advantages = returns_t - values_t
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        for _ in range(self.epochs):
            logits, values = self.net(states)
            dist    = torch.distributions.Categorical(logits=logits)
            new_lp  = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratio   = torch.exp(new_lp - old_lp.detach())
            surr1   = ratio * advantages.detach()
            surr2   = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages.detach()
            loss    = (-torch.min(surr1, surr2).mean()
                       + 0.5 * nn.functional.mse_loss(values.squeeze(), returns_t)
                       - 0.01 * entropy)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()
            self.losses.append(loss.item())
        avg_loss = np.mean(self.losses[-self.epochs:])
        print(f"[PPO] step={self.step:4d}  avg_reward={self.total_reward/max(self.step,1):.3f}  loss={avg_loss:.4f}")
        self.states.clear(); self.actions.clear()
        self.rewards.clear(); self.log_probs.clear()
        self.values.clear();  self.dones.clear()
        if self.step % (self.update_interval * 10) == 0:
            self._save()

    def _save(self):
        torch.save({"model": self.net.state_dict(), "optimizer": self.optimizer.state_dict(), "step": self.step}, self.save_path)
        print(f"[PPO] Model saved -> {self.save_path}")

    def _load(self):
        import os
        if os.path.exists(self.save_path):
            ckpt = torch.load(self.save_path, weights_only=True)
            self.net.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.step = ckpt.get("step", 0)
            print(f"[PPO] Loaded checkpoint from {self.save_path} (step {self.step})")
        else:
            print("[PPO] No checkpoint found, starting fresh.")
