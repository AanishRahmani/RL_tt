import torch
import random
import numpy as np
from collections import deque
from snake_gameAI import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import plot

# =====================
# Hyperparameters
# =====================
MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
GAMMA = 0.9

EPS_START = 1.0
EPS_MIN = 0.01
EPS_DECAY = 0.995


class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = EPS_START

        self.memory = deque(maxlen=MAX_MEMORY)

        self.model = Linear_QNet(16, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=GAMMA)

    # =====================
    # State Representation
    # =====================
    def get_state(self, game):
        head = game.snake[0]
        tail = game.snake[-1]

        # Adjacent points
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        # Current direction
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        # -------- Danger detection --------
        danger_straight = (
                (dir_r and game.is_collision(point_r)) or
                (dir_l and game.is_collision(point_l)) or
                (dir_u and game.is_collision(point_u)) or
                (dir_d and game.is_collision(point_d))
        )

        danger_right = (
                (dir_u and game.is_collision(point_r)) or
                (dir_d and game.is_collision(point_l)) or
                (dir_l and game.is_collision(point_u)) or
                (dir_r and game.is_collision(point_d))
        )

        danger_left = (
                (dir_d and game.is_collision(point_r)) or
                (dir_u and game.is_collision(point_l)) or
                (dir_r and game.is_collision(point_u)) or
                (dir_l and game.is_collision(point_d))
        )

        # -------- Food relative position --------
        food_left = game.food.x < head.x
        food_right = game.food.x > head.x
        food_up = game.food.y < head.y
        food_down = game.food.y > head.y

        # -------- Normalized distances --------
        food_dx = (game.food.x - head.x) / game.w
        food_dy = (game.food.y - head.y) / game.h

        tail_dx = (tail.x - head.x) / game.w
        tail_dy = (tail.y - head.y) / game.h

        # -------- Snake length (normalized) --------
        snake_len_norm = len(game.snake) / (game.w * game.h)

        state = [
            # Danger
            danger_straight,
            danger_right,
            danger_left,

            # Direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food direction (boolean)
            food_left,
            food_right,
            food_up,
            food_down,

            # Food distance (continuous)
            food_dx,
            food_dy,

            # Tail position (continuous)
            tail_dx,
            tail_dy,

            # Snake length
            snake_len_norm,
        ]

        return np.array(state, dtype=np.float32)

    # =====================
    # Memory
    # =====================
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # =====================
    # Training
    # =====================
    def train_long_memory(self):
        if len(self.memory) < BATCH_SIZE:
            mini_sample = list(self.memory)
        else:
            mini_sample = random.sample(self.memory, BATCH_SIZE)

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    # =====================
    # Action Selection
    # =====================
    def get_action(self, state):
        final_move = [0, 0, 0]

        if random.random() < self.epsilon:
            move = random.randint(0, 2)
        else:
            state0 = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                prediction = self.model(state0)
            move = torch.argmax(prediction).item()

        final_move[move] = 1
        return final_move

    def decay_epsilon(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)


# =====================
# Training Loop
# =====================
def train():
    scores = []
    mean_scores = []
    total_score = 0
    record = 0

    agent = Agent()
    game = SnakeGameAI()

    while True:
        # ---- state before move
        state_old = agent.get_state(game)

        # distance to food (for shaping)
        old_dist = abs(game.food.x - game.head.x) + abs(game.food.y - game.head.y)

        # ---- action
        final_move = agent.get_action(state_old)

        # ---- environment step
        reward, done, score = game.play_step(final_move)

        # ---- state after move
        state_new = agent.get_state(game)

        # =====================
        # 🔥 REWARD SHAPING
        # =====================

        # step penalty (very important)
        reward -= 0.01

        # distance-based shaping
        new_dist = abs(game.food.x - game.head.x) + abs(game.food.y - game.head.y)
        if new_dist < old_dist:
            reward += 0.1
        else:
            reward -= 0.1

        # =====================
        # Training
        # =====================
        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            game.reset()
            agent.n_games += 1

            # replay training (every episode)
            agent.train_long_memory()

            # decay exploration
            agent.decay_epsilon()

            if score > record:
                record = score
                agent.model.save()

            print(
                f"Game {agent.n_games} | "
                f"Score {score} | "
                f"Record {record} | "
                f"Epsilon {agent.epsilon:.3f}"
            )

            scores.append(score)
            total_score += score
            mean_scores.append(total_score / agent.n_games)
            plot(scores, mean_scores)


if __name__ == "__main__":
    train()
