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

# Lint as python3
"""Tic tac toe (noughts and crosses), implemented in Python.

This is a demonstration of implementing a deterministic perfect-information
game in Python.

Python games are significantly slower than C++, but it may still be suitable
for prototyping or for small games.

It is possible to run C++ algorithms on Python-implemented games. This is likely
to have good performance if the algorithm simply extracts a game tree and then
works with that (e.g. CFR algorithms). It is likely to be poor if the algorithm
relies on processing and updating states as it goes, e.g., MCTS.
"""

import numpy as np

from open_spiel.python.observation import IIGObserverForPublicInfoGame
import pyspiel

_NUM_PLAYERS = 4
_NUM_ROWS = 8
_NUM_COLS = 8
_NUM_CELLS = _NUM_ROWS * _NUM_COLS
_GAME_TYPE = pyspiel.GameType(
    short_name="python_new_games",
    long_name="Python new_games",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.DETERMINISTIC,
    information=pyspiel.GameType.Information.PERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=_NUM_PLAYERS,
    min_num_players=_NUM_PLAYERS,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=True,
    provides_observation_tensor=True,
    parameter_specification={})
_GAME_INFO = pyspiel.GameInfo(
    num_distinct_actions=_NUM_CELLS,
    max_chance_outcomes=0,
    num_players=4,
    min_utility=-1.0,
    max_utility=1.0,
    utility_sum=0.0,
    max_game_length=_NUM_CELLS)


class NewGamesGame(pyspiel.Game):
  """A Python version of the NewGames game."""

  def __init__(self, params=None):
    super().__init__(_GAME_TYPE, _GAME_INFO, params or dict())

  def new_initial_state(self):
    """Returns a state corresponding to the start of a game."""
    return NewGamesState(self)

  def make_py_observer(self, iig_obs_type=None, params=None):
    """Returns an object used for observing game state."""
    if ((iig_obs_type is None) or
        (iig_obs_type.public_info and not iig_obs_type.perfect_recall)):
      return BoardObserver(params)
    else:
      return IIGObserverForPublicInfoGame(iig_obs_type, params)


class NewGamesState(pyspiel.State):
  """A python version of the Tic-Tac-Toe state."""

  def __init__(self, game):
    """Constructor; should only be called by Game.new_initial_state."""
    super().__init__(game)
    self._cur_player = 0  #現在の手番のプレイヤーID、（０、１，２，３）
    self._player0_score = 0.0   #プレイヤ―の報酬（勝ち＋１、負けー１）
    self._is_terminal = False    #ゲーム終了状態かどうか
    self.board = np.full((_NUM_ROWS, _NUM_COLS), ".")      #盤面の状態、空きますは.表示
    self.board[3][4] = "A"
    self.board[4][3] = "B"
    self.board[3][3] = "C"
    self.board[4][4] = "D"

  # OpenSpiel (PySpiel) API functions are below. This is the standard set that
  # should be implemented by every perfect-information sequential-move game.

  def current_player(self):   #ゲーム終了かプレイヤー交代かを判定
    """Returns id of the next player to move, or TERMINAL if game is over."""
    return pyspiel.PlayerId.TERMINAL if self._is_terminal else self._cur_player   #A if 条件 else B：条件がtureならAを返す　　→ゲーム終了なら終了状態に
                                                                                  #                 条件がfalseならBを返す　　→ゲーム終了じゃないならプレイヤー交代

  def player_to_symbol(self, player):
     return ["A", "B", "C", "D"][player]

  def _legal_actions(self, player=None):   #現在のプレイヤーが石を置ける合法手リスト
    player = self._cur_player if player is None else player
    symbol = self.player_to_symbol(player)

    actions = []

    if self._count_all_stones()[symbol] > 0:
        actions = [a for a in range(_NUM_CELLS) if self.kaeseru(a, symbol) > 0]     #返せるマス抽出

    # if self._count_all_stones()[symbol] == 0:    #自分０の時となりに置ける
    if not actions:    #自分０の時となりに置ける
        possible_positions = []
        for action in range(_NUM_CELLS):
            y, x = _coord(action)     
        # for y in range(self.board.shape[0]):
        #     for x in range(self.board.shape[1]):
            if self.board[y][x] != ".":
                empty_neighbors = get_adjacent_empty_positions(self.board, x, y)
                possible_positions.extend(empty_neighbors)
        self._fallback_positions = list(set(possible_positions))
        actions = [_xy_to_action(x, y) for (x, y) in self._fallback_positions]         

    # print(f'{actions=}')
    return actions
    
  # def kaeseru(self, x, y, iro):
  def kaeseru(self, move, iro):
    y, x = _coord(move)
    if self.board[y][x] != ".":
        return -1 #置けないマス
    total = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            k = 0
            sx = x
            sy = y
            while True:
                sx += dx
                sy += dy
                if sx<0 or sx>7 or sy<0 or sy>7:
                    break
                if self.board[sy][sx]==".":                           #空白なら終了
                    break
                if self.board[sy][sx]!=iro:                       #対戦相手の色を判定
                    k += 1                                     #石の個数をカウント
                if self.board[sy][sx]==iro:   
                    total += k
                    break
    return total
  
  def _count_all_stones(self):     #石の数を数える関数
    """Returns the number of stones for each player on the board."""
    counts = {}
    for symbol in ["A", "B", "C", "D"]:
        counts[symbol] = np.sum(self.board == symbol)
    return counts
  
  def _apply_action(self, action):    #ゲームの一連の流れ
    """Applies the specified action to the state."""
    coord = _coord(action)
    symbol = self.player_to_symbol(self._cur_player)
    self.ishi_utsu(action, symbol)

    if all(self.board.ravel() != "."):
      self._is_terminal = True
    else:
      # self._cur_player = 1 - self._cur_player
      self._cur_player = (self._cur_player + 1) % _NUM_PLAYERS

    # self._team = {0: "A", 1: "B", 2: "A", 3: "B"}      #チーム指定
    # team_winners = set()
    # for pid in range(4):           #4人プレイヤーを指す（pid=プレイヤーID）
    #   if space==0 or all(all(cell != 0 for cell in row) for row in board):   #盤面が埋まったら
    #     team_winners.add(self._teams[pid])                                   #全チームを処理候補に追加
    #    # 引き分けを選定し、引き分けの場合はどちらにも報酬を追加しない処理
    #   if len(team_winners) > 1:  # 複数のチームが勝利候補の場合は引き分けとする
    #       for pid in range(4):
    #           self._player_scores[pid] = 0.0    #引き分けの場合+0
    #   else:
    #       for pid in range(4):
    #           team = self._team[pid]        # 各プレイヤーの勝利チームを取得
    #           if team in team_winners:      # 勝利した場合 +1
    #               self._player_scores[pid] = 1.0
    #           else:                         #それ以外（負け）の場合-1
    #               self._player_scores[pid] = -1.0
    #       if _line_exists(self.board):        #勝利or終了判定
    #         self._is_terminal = True
    #         self._player0_score = 1.0 if self._cur_player == 0 else -1.0
    # else:                                 #ゲームが続く場合
    #     self._cur_player = 1 - self._cur_player  #ゲーム交代

  def ishi_utsu(self, move, iro):
      y, x = _coord(move)
      
      self.board[y][x] = iro
      for dy in range(-1, 2):
          for dx in range(-1, 2):
              k = 0
              sx = x
              sy = y
              while True:                                        #無限ループで繰り返す
                  sx += dx               #sx、syは現在の位置                        #sxとsyの値を変化させていく
                  sy += dy
                  if sx<0 or sx>7 or sy<0 or sy>7:    #盤面の外に出たら終了        
                      break
                  if self.board[sy][sx]==".":                           #空白なら終了
                      break
                  if self.board[sy][sx]!=iro:  
                      k += 1                                     #石の個数をカウント
                  if self.board[sy][sx]==iro:                         #自分の色の石にぶつかった場合
                      for i in range(k):                         
                          sx -= dx                               #逆方向に戻りながら
                          sy -= dy                              
                          self.board[sy][sx] = iro                    #自分の石の色に裏返す
                      break


  def _action_to_string(self, player, action):   #座標やプレイヤーIDを指定の形に変換する関数
    """Action -> string."""
    row, col = _coord(action)   #座標を2次元グリッド上の位置を示す座標に変換
    player_map = {0: "A", 1: "B", 2: "C", 3: "D"}    #プレイヤーIDと名前の変換
    return "{}({},{})".format(player_map.get(player, "?"), row, col)

  def is_terminal(self):     #ゲーム終了判定
    """Returns True if the game is over."""
    return self._is_terminal

  def returns(self):    #報酬設定
    # if self._team_winner == "A":
    #     team_a_score, team_b_score = 1.0, -1.0
    # elif self._team_winner == "B":
    #     team_a_score, team_b_score = -1.0, 1.0
    # else:  # 引き分けなど
    #     team_a_score, team_b_score = 0.0, 0.0
    # return [team_a_score, team_b_score, team_a_score, team_b_score]
    return self.ishino_kazu()
  
  def ishino_kazu(self,):
    kazu = [0] * _NUM_PLAYERS
    for player in range(_NUM_PLAYERS):
      symbol = self.player_to_symbol(player)
      for action in range(_NUM_CELLS):
        y, x = _coord(action)
        if self.board[y, x] == symbol:
           kazu[player] += 1
    return kazu

  def __str__(self):    #盤面を文字列化
    """String for debug purposes. No particular semantics are required."""
    return _board_to_string(self.board)


class BoardObserver:    #ゲームの状態（盤面）をエージェントが観察できる形式に変換するためのクラス
  """Observer, conforming to the PyObserver interface (see observation.py)."""

  def __init__(self, params):    #観察テンソルの初期化
    """Initializes an empty observation tensor."""
    if params:     #外部からのパラメータがある場合エラー出す（初期化のため）
      raise ValueError(f"Observation parameters not supported; passed {params}")
    # The observation should contain a 1-D tensor in `self.tensor` and a
    # dictionary of views onto the tensor, which may be of any shape.
    # Here the observation is indexed `(cell state, row, column)`.
    shape = (1 + _NUM_PLAYERS, _NUM_ROWS, _NUM_COLS)  #テンソルの形状を定義、1 + _NUM_PLAYERS:プレイヤーに加えて空白の状態を示すのも必要だから＋１
                                                                          # _NUM_ROWS:行数、 _NUM_COLS：列数
    self.tensor = np.zeros(np.prod(shape), np.float32)   #shapeの総要素数（掛け算）→1次元で表せる（メモリ管理や処理効率のため）
    self.dict = {"observation": np.reshape(self.tensor, shape)}   #理論的に多次元にする（物理的には1次元もまま）

  def set_from(self, state, player):     #現在の盤面状態 state.board をテンソルに反映
    """Updates `tensor` and `dict` to reflect `state` from PoV of `player`."""
    del player   #プレイヤーの削除（このメソッドでは使わないため）
    # We update the observation via the shaped tensor since indexing is more
    # convenient than with the 1-D tensor. Both are views onto the same memory.
    obs = self.dict["observation"]    #テンソル取得
    obs.fill(0)      #盤面の初期化
    for row in range(_NUM_ROWS):    #行ループ
      for col in range(_NUM_COLS):  #列ループ
        cell_state = ".ABCD".index(state.board[row, col])   #セルの文字を数値に変換
        obs[cell_state, row, col] = 1    #テンソル更新

  def string_from(self, state, player):    #盤面状態を文字列として取得
    """Observation of `state` from the PoV of `player`, as a string."""
    del player
    return _board_to_string(state.board)


# Helper functions for game details.

def is_board_full(board):   #盤面が全て埋まっているかを判定する関数
    return not np.any(board == '.')

def get_team_winner(board):    #石の数を数えて勝者のプレイヤーを返す関数
    """Returns the list of players in the winning team based on total stone count."""
    team_A = ['A', 'C']     #チーム定義
    team_B = ['B', 'D']

    # 各チームの石の合計数を計算
    count_A = sum(np.count_nonzero(board == p) for p in team_A)
    count_B = sum(np.count_nonzero(board == p) for p in team_B)

    # 勝利チームのメンバーを返す（同点なら両チーム）
    if count_A > count_B:
        return team_A
    elif count_B > count_A:
        return team_B
    else:
        return team_A + team_B  # 同点なら全員に報酬

#def _line_value(line):    #勝利ラインがあるかチェックし、勝者の記号を返す
 # """Checks a possible line, returning the winning symbol if any."""
  #if all(line == "x") or all(line == "o"):
   # return line[0]


#def _line_exists(board):   #盤面に勝利ラインがあるかチェックし、勝者の記号を返す
 # """Checks if a line exists, returns "x" or "o" if so, and None otherwise."""
  #return (_line_value(board[0]) or _line_value(board[1]) or
   #       _line_value(board[2]) or _line_value(board[:, 0]) or
    #      _line_value(board[:, 1]) or _line_value(board[:, 2]) or
     #     _line_value(board.diagonal()) or
      #    _line_value(np.fliplr(board).diagonal()))




def _coord(move):   #1次元の行動ID（例：0〜63）を、盤面上の座標 (row, col) に変換
  """Returns (row, col) from an action id."""
  return (move // _NUM_COLS, move % _NUM_COLS)

def _xy_to_action(x, y):
  return x + y*_NUM_COLS
   

def _board_to_string(board):   #盤面を人間が読める文字列形式に変換
  """Returns a string representation of the board."""
  return "\n".join("".join(row) for row in board)


def get_adjacent_empty_positions(board, x, y):   #隣接するマス抽出リスト
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),          (0, 1),
                  (1, -1),  (1, 0), (1, 1)]
    height, width = board.shape
    empty_positions = []

    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            if board[ny][nx] == ".":
                empty_positions.append((nx, ny))
    return empty_positions


# Register the game with the OpenSpiel library

pyspiel.register_game(_GAME_TYPE, NewGamesGame)