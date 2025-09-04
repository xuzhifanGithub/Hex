# src/core/hexSimulator.py
import numpy as np
import copy


# 棋盘实体
EMPTY = 0
WHITE_HEX = -1
BLACK_HEX = 1

class HexSimulator:
    """
    海克斯棋（Hex）核心规则：
    - 棋盘状态、落子与合法性判断
    - 胜负判定（黑棋连接上下边 / 白棋连接左右边）
    - 历史记录与悔棋
    """
    def __init__(self, size=11):
        self.size = size
        self.board = np.zeros((size, size), dtype=np.int8)
        self.current_player = BLACK_HEX
        self.history = []
        self.game_over = False
        self.winner = 0
        self.winPro = -1
        self.reset()

    def reset(self):
        """重置游戏到初始状态。"""
        self.board.fill(EMPTY)
        self.current_player = BLACK_HEX
        # 开局保存一次状态，便于悔棋回退
        self.history = [self.board.copy()]
        self.game_over = False
        self.winner = 0

    def save_state(self):
        """保存当前棋盘状态到历史记录。"""
        self.history.append(self.board.copy())

    # src/core/hexSimulator.py
    def undo(self):
        """悔棋，撤销最近一步。"""
        if len(self.history) > 1:
            # 弹出当前状态，恢复为上一个状态
            self.history.pop()
            self.board = self.history[-1].copy()
            # 翻转当前行动方，回到落子前
            self.current_player *= -1
            self.game_over = False
            self.winner = 0

            # 获取上一步落子位置并返回
            last_move = None
            if len(self.history) > 1:
                # 找到历史记录中倒数第二个状态，与倒数第一个状态的差异
                prev_board = self.history[-2]
                current_board = self.history[-1]
                diff = current_board - prev_board
                # 找到非零元素的位置，即为落子位置
                r, c = np.where(diff != 0)
                if r.size > 0:
                    last_move = (int(r[0]), int(c[0]))

            return True, last_move

        # 如果无法悔棋，则返回 False 和 None
        return False, None

    def get_valid_moves(self, board_state=None):
        """
        获取当前局面所有可落子的位置（空位即合法）。
        """
        current_board = self.board if board_state is None else board_state
        moves = []
        for r in range(self.size):
            for c in range(self.size):
                if current_board[r, c] == EMPTY:
                    moves.append((r, c))
        return moves

    def check_game_over_for(self, player):
        """
        针对给定玩家检查是否已经连通其目标边界。
        黑棋（-1）：连接上下边；白棋（+1）：连接左右边。
        """
        if player == BLACK_HEX:
            # 黑棋：上 -> 下
            return self._check_connection(0, self.size - 1, BLACK_HEX, horizontal=False)
        else:
            # 白棋：左 -> 右
            return self._check_connection(0, self.size - 1, WHITE_HEX, horizontal=True)

    def _check_connection(self, start_side, end_side, player, horizontal=False):
        """
        BFS 判断玩家是否连通两侧边界。
        horizontal=False：检查上下；horizontal=True：检查左右。
        """
        import collections
        visited = set()
        queue = collections.deque()

        if horizontal:
            # 左边起点
            for r in range(self.size):
                if self.board[r, start_side] == player:
                    queue.append((r, start_side))
                    visited.add((r, start_side))
        else:
            # 上边起点
            for c in range(self.size):
                if self.board[start_side, c] == player:
                    queue.append((start_side, c))
                    visited.add((start_side, c))

        # 六邻接方向
        directions = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]

        while queue:
            r, c = queue.popleft()

            # 是否到达对边
            if horizontal and c == end_side:
                return True
            if not horizontal and r == end_side:
                return True

            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.size and 0 <= nc < self.size and
                    (nr, nc) not in visited and self.board[nr, nc] == player
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    def execute_turn(self, pos):
        """
        执行一次落子（给当前玩家在空位 pos 落子）。
        落子流程：
        1) 落子
        2) 保存状态（供悔棋）
        3) 以“刚刚落子的一方”为对象检查胜负
        4) 若未结束，再切换玩家
        """
        if self.game_over:
            return False

        r, c = pos
        if not (0 <= r < self.size and 0 <= c < self.size):
            return False
        if self.board[r, c] != EMPTY:
            return False

        # 1) 落子
        self.board[r, c] = self.current_player
        last_player = self.current_player

        # 2) 保存局面（落子后）
        self.save_state()

        # 3) 胜负判定针对刚落子的一方
        if self.check_game_over_for(last_player):
            self.game_over = True
            self.winner = last_player
            self.current_player *= -1
            return True

        # 4) 切换到下一位
        self.current_player *= -1
        return True

    def current_state(self):
        """
        返回当前棋盘状态，从当前玩家视角。
        输出形状: (4, size, size)

        四个平面含义:
        0: 当前玩家棋子
        1: 对手棋子
        2: 上一步落子位置
        3: 当前玩家身份（1表示轮到当前玩家）
        """
        square_state = np.zeros((4, self.size, self.size), dtype=np.float32)

        if np.any(self.board != EMPTY):
            # 当前玩家的棋子
            square_state[0][self.board == self.current_player] = 1.0
            # 对手的棋子
            square_state[1][self.board == -self.current_player] = 1.0
            # 上一步落子
            if len(self.history) > 1:
                prev_board = self.history[-2]
                diff = self.board - prev_board
                r, c = np.where(diff != 0)
                if r.size > 0:
                    square_state[2, r[0], c[0]] = 1.0

        # 当前玩家身份平面
        square_state[3, :, :] = 1.0  # 统一用1表示轮到当前玩家

        # 翻转行方向，使网络始终从当前玩家视角看棋盘
        return square_state[:, ::-1, :]

    def start_play(self, player1, player2, is_shown=True):
        """
        开始一局 Hex 对弈。

        参数：
        - player1: 玩家1（对象，需要实现 get_action(board) 方法）
        - player2: 玩家2（对象，需要实现 get_action(board) 方法）
        - start_player: 0 表示 player1 先手，1 表示 player2 先手
        - is_shown: 是否打印棋盘
        返回：
        - winner: 获胜方（BLACK_HEX 或 WHITE_HEX），未分胜负返回 0
        """
        # 初始化棋盘
        self.reset()

        players = {BLACK_HEX: player1, WHITE_HEX: player2}

        # 打印初始棋盘
        if is_shown:
            print(self.board)

        # 游戏循环
        while not self.game_over:
            current_player = self.current_player
            player_in_turn = players[current_player]

            # 获取落子动作
            move = player_in_turn.get_action(copy.deepcopy(self))
            r, c = move//self.size, move%self.size
            move = (r,c)
            success = self.execute_turn(move)

            if not success:
                print(f"非法落子: {move}, 玩家 {current_player}")
                return 0  # 非法情况下返回 0

            # 显示棋盘
            if is_shown:
                print(self.board)

        # 返回赢家
        return self.winner

    def start_self_play(self, player, is_shown=0, temp=1e-3):
        """使用 MCTS 玩家进行一次自我对弈，重用搜索树，
           并收集每一步的 (state, mcts_probs, winner_z) 用于训练。

           参数:
               player: MCTS 玩家（需实现 get_action(board, temp, return_prob) 方法）
               is_shown: 是否显示棋盘（0=不显示，1=显示）
               temp: 策略采样温度系数，控制动作多样性

           返回:
               winner: 胜者（BLACK_HEX/WHITE_HEX），平局返回 0
               play_data: 每一步的 (state, mcts_probs, winner_z)
        """
        self.reset()  # 重置棋盘到初始状态
        p1, p2 = BLACK_HEX, WHITE_HEX  # 玩家标识
        states, mcts_probs, current_players = [], [], []  # 存储棋盘状态、MCTS动作概率、当前玩家

        while True:
            # 使用 MCTS 获取下一步动作及概率
            move, move_probs = player.get_action(self, temp=temp, return_prob=1)

            # 存储当前状态
            states.append(self.current_state())  # 当前棋盘状态（4平面）
            mcts_probs.append(move_probs)  # 对应动作概率
            current_players.append(self.current_player)  # 当前玩家标识
            r = move // self.size
            c = move % self.size

            # 执行落子
            self.execute_turn((r,c))

            # 可视化棋盘
            if is_shown:
                print(self.board)

            # 检查游戏是否结束
            if self.game_over:
                # 从每个状态对应玩家角度计算胜负标记
                winners_z = np.zeros(len(current_players), dtype=np.float32)
                if self.winner != 0:  # 有胜者
                    winners_z[np.array(current_players) == self.winner] = 1.0
                    winners_z[np.array(current_players) != self.winner] = -1.0
                # 重置 MCTS 根节点（下一盘可重用搜索树）
                player.reset_player()

                # 打印胜负信息
                if is_shown:
                    if self.winner != 0:
                        print("Game end. Winner is player:", self.winner)
                    else:
                        print("Game end. Tie")

                # 返回胜者及训练数据
                return self.winner, zip(states, mcts_probs, winners_z)








