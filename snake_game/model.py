import torch
import torch.nn as nn
import torch.optim as optim
import os
from copy import deepcopy


class Linear_QNet(nn.Module):
    """
    Improved Dueling DQN for Snake
    """

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Value stream V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

        # Advantage stream A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        x = self.feature(x)
        value = self.value_stream(x)
        advantage = self.advantage_stream(x)

        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def save(self, file_name="model.pth"):
        os.makedirs("./model", exist_ok=True)
        torch.save(self.state_dict(), os.path.join("./model", file_name))


class QTrainer:
    """
    Stable Double DQN Trainer for Snake
    """

    def __init__(self, model, lr, gamma):
        self.model = model
        self.target_model = deepcopy(model)
        self.target_model.eval()

        self.gamma = gamma
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()

        self.update_count = 0
        self.target_update_freq = 250

    def train_step(self, state, action, reward, next_state, done):
        state = torch.tensor(state, dtype=torch.float32)
        next_state = torch.tensor(next_state, dtype=torch.float32)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float32)

        if state.dim() == 1:
            state = state.unsqueeze(0)
            next_state = next_state.unsqueeze(0)
            action = action.unsqueeze(0)
            reward = reward.unsqueeze(0)
            done = (done,)

        pred_q = self.model(state)
        target_q = pred_q.clone().detach()

        for idx in range(len(done)):
            Q_new = reward[idx]

            if not done[idx]:
                with torch.no_grad():
                    next_q_main = self.model(next_state[idx])
                    best_action = torch.argmax(next_q_main).item()

                    next_q_target = self.target_model(next_state[idx])
                    Q_new = reward[idx] + self.gamma * next_q_target[0][best_action]

            action_idx = torch.argmax(action[idx]).item()
            target_q[idx][action_idx] = Q_new

        loss = self.criterion(pred_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return loss.item()
