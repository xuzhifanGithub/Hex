# -*- coding: utf-8 -*-
"""
基于 AlphaGo Zero 风格的蒙特卡洛树搜索（MCTS），
使用策略-价值网络（policy-value network）来指导树搜索和评估叶子节点。
"""

import numpy as np
import copy
# # 获取当前脚本的绝对路径
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.join(current_dir, '..', '..')
# # 将项目的根目录添加到 sys.path
# sys.path.append(project_root)
# from src.core.hexSimulator import HexSimulator, WHITE_HEX, BLACK_HEX

def softmax(x):
    """计算 softmax 概率分布"""
    probs = np.exp(x - np.max(x))
    probs /= np.sum(probs)
    return probs


class TreeNode(object):
    """MCTS 树中的一个节点。

    每个节点记录：
    - 自己的价值 Q（即平均评估值）
    - 先验概率 P（来自策略网络）
    - 基于访问次数调整后的探索项 u
    """

    def __init__(self, parent, prior_p):
        self._parent = parent  # 父节点
        self._children = {}  # 子节点，映射：动作 → TreeNode
        self._n_visits = 0   # 访问次数
        self._Q = 0          # 该节点的平均价值
        self._u = 0          # UCB 探索项
        self._P = prior_p    # 策略网络给出的先验概率

    def expand(self, action_priors):
        """扩展节点：根据 (action, prob) 创建子节点
        action_priors: 策略网络给出的动作-概率对列表
        """
        for action, prob in action_priors:
            if action not in self._children:
                self._children[action] = TreeNode(self, prob)

    def select(self, c_puct):
        """在子节点中选择使 Q+U 最大的动作。
        返回：(action, next_node)
        """
        return max(self._children.items(),
                   key=lambda act_node: act_node[1].get_value(c_puct))

    def update(self, leaf_value):
        """更新当前节点的价值信息
        leaf_value: 从当前玩家视角的子树评估值
        """
        self._n_visits += 1
        # Q 值更新为逐步平均值
        self._Q += 1.0*(leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value):
        """递归更新：从叶子向根节点回溯更新。
        leaf_value: 当前玩家的视角值
        """
        # 如果不是根节点，先更新父节点（注意取反，因为轮换玩家）
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct):
        """计算该节点的 UCB 评分：Q + U
        c_puct: 控制探索程度的常数
        """
        self._u = (c_puct * self._P *
                   np.sqrt(self._parent._n_visits) / (1 + self._n_visits))
        return self._Q + self._u

    def is_leaf(self):
        """是否为叶子节点（即没有扩展过子节点）。"""
        return self._children == {}

    def is_root(self):
        """是否为根节点"""
        return self._parent is None


class MCTS(object):
    """蒙特卡洛树搜索的实现"""

    def __init__(self, policy_value_fn, c_puct=5, n_playout=10000):
        """
        policy_value_fn: 策略-价值函数
            输入：棋盘状态
            输出：(动作-概率列表, 价值评估 v ∈ [-1,1])
        c_puct: 控制探索程度的常数，越大越依赖策略先验
        n_playout: 每次决策运行的模拟次数
        """
        self._root = TreeNode(None, 1.0)   # 初始化根节点
        self._policy = policy_value_fn     # 策略-价值函数
        self._c_puct = c_puct              # UCB 探索常数
        self._n_playout = n_playout        # 模拟次数

    def _playout(self, simulator):
        """执行一次从根到叶的模拟（playout），并回溯更新节点。
        state: 当前棋盘状态（会被原地修改，因此要传入副本）
        """
        node = self._root
        # 1. 从根节点开始，选择动作直到到达叶子
        while(1):
            if node.is_leaf():
                break
            action, node = node.select(self._c_puct)
            r = action//simulator.size
            c = action%simulator.size
            simulator.execute_turn((r,c))

        # 2. 使用策略-价值网络评估叶子
        action_probs, leaf_value = self._policy(simulator)

        # 3. 检查是否终局
        end = simulator.game_over
        if not end:
            # 非终局则扩展叶子节点
            node.expand(action_probs)
        else:
            # 终局时直接使用真实结果作为叶子价值
            leaf_value = (
                -1.0
            )

        # 4. 回溯更新
        node.update_recursive(-leaf_value)

    def get_move_probs(self, simulator, temp=1e-3):
        """运行所有模拟，并返回动作及其概率分布
        state: 当前棋盘状态
        temp: 温度参数（越小越倾向于选择概率最大的动作）
        """
        for n in range(self._n_playout):
            simulator_copy = copy.deepcopy(simulator)
            self._playout(simulator_copy)

        # 根据根节点子节点的访问次数计算概率
        act_visits = [(act, node._n_visits)
                      for act, node in self._root._children.items()]
        acts, visits = zip(*act_visits)
        act_probs = softmax(1.0/temp * np.log(np.array(visits) + 1e-10))

        return acts, act_probs

    def update_with_move(self, last_move):
        """根据对手的落子更新树，复用已有子树"""
        if last_move in self._root._children:
            self._root = self._root._children[last_move]
            self._root._parent = None
        else:
            # 如果对手的落子不在子树中，则重建树
            self._root = TreeNode(None, 1.0)

    def __str__(self):
        return "MCTS"


class MCTSPlayer(object):
    """基于 MCTS 的 AI 玩家"""

    def __init__(self, policy_value_function,
                 c_puct=5, n_playout=2000, is_selfplay=0):
        self.mcts = MCTS(policy_value_function, c_puct, n_playout)
        self._is_selfplay = is_selfplay  # 是否为自我对弈模式

    def set_player_ind(self, p):
        """设置玩家编号"""
        self.player = p

    def reset_player(self):
        """重置玩家（重置搜索树）"""
        self.mcts.update_with_move(-1)

    def get_action(self, simulator, temp=1e-3, return_prob=0 ,return_max_attempt=0):
        """根据当前棋盘选择动作
        board: 棋盘对象
        temp: 温度参数，调节探索程度
        return_prob: 是否返回动作概率分布（训练时需要）
        """
        sensible_moves = simulator.get_valid_moves()  # 所有合法落子
        move_probs = np.zeros(simulator.size*simulator.size)  # 初始化概率向量
        if len(sensible_moves) > 0:
            acts, probs = self.mcts.get_move_probs(simulator, temp)
            move_probs[list(acts)] = probs
            if self._is_selfplay:
                # 自我对弈时加入 Dirichlet 噪声，增加探索
                move = np.random.choice(
                    acts,
                    p=0.75*probs + 0.25*np.random.dirichlet(0.3*np.ones(len(probs)))
                )
                # 更新根节点，复用已有子树
                self.mcts.update_with_move(move)
            else:
                # 默认温度 temp=1e-3，相当于贪心选择
                move = np.random.choice(acts, p=probs)
                # 对抗时不复用子树，重置搜索
                self.mcts.update_with_move(-1)
#                location = board.move_to_location(move)
#                print("AI 落子: %d,%d\n" % (location[0], location[1]))

            if return_max_attempt:
                return move, move_probs,self.mcts._root._n_visits

            if return_prob:
                return move, move_probs
            else:
                return move
        else:
            print("警告：棋盘已满，无法落子")

    def __str__(self):
        return "MCTS {}".format(self.player)
