# Copyright 2019 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DQN agents trained on Breakthrough by independent Q-learning."""

from absl import app
from absl import flags
from absl import logging
import numpy as np
import os
import torch

from open_spiel.python import rl_environment
from open_spiel.python.algorithms import random_agent
from open_spiel.python.pytorch import dqn
from open_spiel.python import games  # pylint: disable=unused-import
import pyspiel
FLAGS = flags.FLAGS

# Training parameters
#flags.DEFINE_string("checkpoint_dir", "/tmp/dqn_test",
#
#                     "Directory to save/load the agent models.")


flags.DEFINE_string(
    "checkpoint_dir",
    os.path.expanduser("~/models/dqn_test"),
    "Directory to save model checkpoints."
)
flags.DEFINE_integer(
    "save_every", int(1e4),
    "Episode frequency at which the DQN agent models are saved.")
flags.DEFINE_integer("num_train_episodes", int(1e6),
                     "Number of training episodes.")
flags.DEFINE_integer(
    "eval_every", 1000,
    "Episode frequency at which the DQN agents are evaluated.")
flags.DEFINE_bool("load_agents", False, "Whether to load agents from checkpoint.")

# DQN model hyper-parameters
flags.DEFINE_list("hidden_layers_sizes", [64, 64],   #Qネットワーク構造を定義
                  "Number of hidden units in the Q-Network MLP.")
flags.DEFINE_integer("replay_buffer_capacity", int(1e5),   #ハイパーパラメータ「リプレイバッファの容量」を定義
                     "Size of the replay buffer.")     
flags.DEFINE_integer("batch_size", 32,              #リプレイバッファから何個の遷移（経験）を取り出して1回の学習に使うかを定義    
                     "Number of transitions to sample at each learning step.")


def eval_against_random_bots(env, trained_agents, random_agents, num_episodes):    #学習済みエージェントをランダムエージェントと対戦させて評価するための関数
  """Evaluates `trained_agents` against `random_agents` for `num_episodes`."""
  num_players = len(trained_agents)
  sum_episode_rewards = np.zeros(num_players)
  for player_pos in range(num_players):
    cur_agents = random_agents[:]
    cur_agents[player_pos] = trained_agents[player_pos]
    for _ in range(num_episodes):
      time_step = env.reset()
      episode_rewards = 0
      while not time_step.last():
        player_id = time_step.observations["current_player"]
        if env.is_turn_based:
          agent_output = cur_agents[player_id].step(
              time_step, is_evaluation=True)
          action_list = [agent_output.action]
        else:
          agents_output = [
              agent.step(time_step, is_evaluation=True) for agent in cur_agents
          ]
          action_list = [agent_output.action for agent_output in agents_output]
        time_step = env.step(action_list)
        episode_rewards += time_step.rewards[player_pos]
      sum_episode_rewards[player_pos] += episode_rewards
  return sum_episode_rewards / num_episodes


def main(_):
  # 保存先ディレクトリを作成（存在しない場合のみ）
  os.makedirs(FLAGS.checkpoint_dir, exist_ok=True)

  device=torch.device('cuda')
  
  game = "python_new_games"
  num_players = 4

  env_configs = {"columns": 8, "rows": 8}
  env = rl_environment.Environment(game)
  info_state_size = env.observation_spec()["info_state"][0]
  num_actions = env.action_spec()["num_actions"]

  # Ensure checkpoint directory exists
  os.makedirs(FLAGS.checkpoint_dir, exist_ok=True)

  # random agents for evaluation
  random_agents = [
      random_agent.RandomAgent(player_id=idx, num_actions=num_actions)
      for idx in range(num_players)
  ]

  hidden_layers_sizes = [int(l) for l in FLAGS.hidden_layers_sizes]

  # pylint: disable=g-complex-comprehension
  agents = [
      dqn.DQN(
          player_id=idx,
          state_representation_size=info_state_size,
          num_actions=num_actions,
          hidden_layers_sizes=hidden_layers_sizes,
          replay_buffer_capacity=FLAGS.replay_buffer_capacity,
          batch_size=FLAGS.batch_size,
          device=device
      )
      for idx in range(num_players)
  ]

  for ep in range(FLAGS.num_train_episodes):
    if (ep + 1) % FLAGS.eval_every == 0:
      r_mean = eval_against_random_bots(env, agents, random_agents, 1000)
      logging.info("[%s] Mean episode rewards %s", ep + 1, r_mean)
    if (ep + 1) % FLAGS.save_every == 0:
      for agent in agents:
        save_path = os.path.join(FLAGS.checkpoint_dir, f"agent_{agent.player_id}.pt")
        agent.save(save_path)
        logging.info("Saved agent %d to %s", agent.player_id, save_path)


    time_step = env.reset()
    while not time_step.last():
      player_id = time_step.observations["current_player"]
      if env.is_turn_based:
        agent_output = agents[player_id].step(time_step)
        action_list = [agent_output.action]
      else:
        agents_output = [agent.step(time_step) for agent in agents]
        action_list = [agent_output.action for agent_output in agents_output]
      time_step = env.step(action_list)

    # Episode is over, step all agents with final info state.
    for agent in agents:
      agent.step(time_step)

  # main() の中でロード処理を追加
  if FLAGS.load_agents:
    for agent in agents:
      load_path = os.path.join(FLAGS.checkpoint_dir, f"agent_{agent.player_id}.pt")
      if os.path.exists(load_path):
        agent.load(load_path)
        logging.info("Loaded agent %d from %s", agent.player_id, load_path)
      else:
        logging.warning("Checkpoint not found for agent %d at %s", agent.player_id, load_path)

   


if __name__ == "__main__":
  app.run(main)
