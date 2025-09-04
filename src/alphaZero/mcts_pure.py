# -*- coding: utf-8 -*-
"""
纯粹版蒙特卡洛树搜索（MCTS）的实现
"""

import numpy as np
import copy
import sys
import os
from operator import itemgetter
# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..', '..')
# 将项目的根目录添加到 sys.path
sys.path.append(project_root)
from src.core.hexSimulator import HexSimulator, WHITE_HEX, BLACK_HEX


def rollout_policy_fn(simulator):
    """在模拟阶段使用的策略函数：粗糙且快速的版本。"""
    # 随机选择动作（即 rollout 随机落子）
    action_probs = np.random.rand(len(simulator.get_valid_moves()))
    return zip(simulator.get_valid_moves(), action_probs)


def policy_value_fn(simulator):
    """策略-价值函数：输入一个棋盘状态，输出动作概率分布和状态得分。
    这里是纯 MCTS，所以使用均匀分布，状态得分固定为 0。
    返回值：
        - 一个列表，每个元素是 (动作, 概率)
        - 当前局面的估值分数（范围 [-1,1]），此处为 0
    """
    action_probs = np.ones(len(simulator.get_valid_moves())) / len(simulator.get_valid_moves())
    return zip(simulator.get_valid_moves(), action_probs), 0


class TreeNode(object):
    """MCTS 树的节点。
    每个节点存储以下信息：
        - Q：节点的平均价值（从所有访问中累计得到）
        - P：先验概率（来自策略函数的指导）
        - u：基于访问次数调整后的探索得分
        - n_visits：访问次数
        - children：子节点（字典，键为动作，值为子 TreeNode）
    """

    def __init__(self, parent, prior_p):
        self._parent = parent
        self._children = {}  # 动作 -> TreeNode 的映射
        self._n_visits = 0
        self._Q = 0          # 节点价值
        self._u = 0          # 探索值
        self._P = prior_p    # 先验概率

    def expand(self, action_priors):
        """扩展子树：根据策略函数返回的动作概率，生成子节点。
        参数：
            action_priors: [(动作, 先验概率), ...]
        """
        for action, prob in action_priors:
            if action not in self._children:
                self._children[action] = TreeNode(self, prob)

    def select(self, c_puct):
        """在所有子节点中选择 UCT 公式得分最大的动作。
        返回：(动作, 下一个子节点)
        """
        return max(self._children.items(),
                   key=lambda act_node: act_node[1].get_value(c_puct))

    def update(self, leaf_value):
        """根据叶节点的评估值更新本节点。
        参数：
            leaf_value: 从当前玩家视角出发的局面评估值
        """
        # 增加访问次数
        self._n_visits += 1
        # 更新 Q：采用所有访问值的运行平均数
        self._Q += 1.0 * (leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value):
        """递归更新祖先节点（从叶子往根更新）。"""
        # 先更新父节点（取相反值，因为对手视角）
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        # 再更新当前节点
        self.update(leaf_value)

    def get_value(self, c_puct):
        """计算当前节点的 UCT 价值。
        公式由两部分组成：
            Q：当前节点的价值平均值
            u：探索奖励（依赖 P 和父节点访问次数）
        参数：
            c_puct: 控制探索和利用的权衡系数
        返回：Q + u
        """
        self._u = (c_puct * self._P *
                   np.sqrt(self._parent._n_visits) / (1 + self._n_visits))
        return self._Q + self._u

    def is_leaf(self):
        """判断是否是叶子节点（即没有子节点）。"""
        return self._children == {}

    def is_root(self):
        """判断是否是根节点。"""
        return self._parent is None


class MCTS(object):
    """蒙特卡洛树搜索的简单实现。"""

    def __init__(self, policy_value_fn, c_puct=5, n_playout=10000):
        """
        参数：
            policy_value_fn: 策略-价值函数
                输入：棋盘状态
                输出：动作概率分布 + 当前局面的分数（[-1,1]）
            c_puct: 控制探索和利用的参数。越大则越依赖先验概率。
            n_playout: 每次选择动作前，运行的模拟次数
        """
        self._root = TreeNode(None, 1.0)
        self._policy = policy_value_fn
        self._c_puct = c_puct
        self._n_playout = n_playout

    def _playout(self, simulator):
        """执行一次模拟，从根节点到叶子节点，得到评估值并反向回传。
        注意：state 会被修改，因此调用时必须传入副本。
        """
        node = self._root
        while True:
            if node.is_leaf():
                break
            # 根据 UCT 选择动作
            action, node = node.select(self._c_puct)
            simulator.execute_turn(action)

        # 在叶子节点展开新子节点
        action_probs, _ = self._policy(simulator)
        # 检查游戏是否结束
        end = simulator.game_over
        if not end:
            node.expand(action_probs)
        # 随机 rollout 评估叶子节点价值
        leaf_value = self._evaluate_rollout(simulator)
        # 反向更新父节点链上的价值
        node.update_recursive(-leaf_value)

    def _evaluate_rollout(self, simulator, limit=1000):
        """使用随机策略（rollout）模拟到终局，返回结果。
        返回值：
            +1：当前玩家获胜
            -1：对手获胜
             0：平局
        参数：
            limit: rollout 最大步数（防止无限循环）
        """
        player = simulator.current_player
        for i in range(limit):
            end = simulator.game_over
            if end:
                break
            # 随机选择一个动作
            action_probs = rollout_policy_fn(simulator)
            max_action = max(action_probs, key=itemgetter(1))[0]
            simulator.execute_turn(max_action)
        else:
            # 如果达到最大步数还没结束，发出警告
            print("WARNING: rollout reached move limit")

        return 1 if simulator.winner == player else -1

    def get_move(self, simulator, return_info=0):
        """运行多次模拟，并返回访问次数最多的动作。
        参数：
            state: 当前棋盘状态
        返回：
            选定的动作
        """
        for n in range(self._n_playout):
            simulator_copy = copy.deepcopy(simulator)
            self._playout(simulator_copy)

        best_move_node = max(self._root._children.items(),
                             key=lambda act_node: act_node[1]._n_visits)[1]
        best_move = [
            action for action, node in self._root._children.items()
            if node is best_move_node
        ][0]
        best_move_value = best_move_node._Q
        best_move_attempt = best_move_node._n_visits

        if return_info == 1:
            return best_move, best_move_value, best_move_attempt
        else:
            # 选择访问次数最多的子节点对应的动作
            return best_move

    def update_with_move(self, last_move):
        """根据最新落子更新根节点：
        - 如果此动作在已有子树中，则进入该子树
        - 否则重新建立一个新的根节点
        """
        if last_move in self._root._children:
            self._root = self._root._children[last_move]
            self._root._parent = None
        else:
            self._root = TreeNode(None, 1.0)

    def __str__(self):
        return "MCTS"


class MCTSPlayer(object):
    """基于 MCTS 的 AI 玩家"""
    def __init__(self, c_puct=5, n_playout=2000):
        # 初始化一个 MCTS 实例
        self.mcts = MCTS(policy_value_fn, c_puct, n_playout)

    def set_player_ind(self, p):
        """设置玩家编号（1 或 -1）。"""
        self.player = p

    def reset_player(self):
        """重置 MCTS 根节点。"""
        self.mcts.update_with_move(-1)

    def get_action(self, simulator, return_info=0):
        """根据当前棋盘选择一个动作。"""
        sensible_moves = simulator.get_valid_moves()
        if len(sensible_moves) > 0:
            if return_info == 1:
                move, value, attempt = self.mcts.get_move(simulator,return_info)
            else:
                move = self.mcts.get_move(simulator)

            # 每次落子后，重置 MCTS 的根节点
            self.mcts.update_with_move(-1)

            if isinstance(move, tuple) and len(move) == 2:
                row, col = move
                move = row * simulator.size + col  # 例如 (2, 3) -> 23

            if return_info ==1:
                return move, value, attempt
            else:
                return move
        else:
            print("WARNING: the board is full")

    def __str__(self):
        return "MCTS {}".format(self.player)

if __name__ == '__main__':
    mctsPlayer1 = MCTSPlayer()
    mctsPlayer2 = MCTSPlayer()
    simulator = HexSimulator(size=6)
    ret = simulator.start_play(mctsPlayer1,mctsPlayer2)
    print(ret)