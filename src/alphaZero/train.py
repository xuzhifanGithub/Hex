# -*- coding: utf-8 -*-
"""
训练流水线的实现。
"""

from __future__ import print_function
import random
import numpy as np
from collections import defaultdict, deque
from mcts_pure import MCTSPlayer as MCTS_Pure
from mcts_alphaZero import MCTSPlayer


import sys
import os
# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..', '..')
# 将项目的根目录添加到 sys.path
sys.path.append(project_root)
from src.core.hexSimulator import HexSimulator, WHITE_HEX, BLACK_HEX
from src.alphaZero.policy_value_net_pytorch import PolicyValueNet
import matplotlib.pyplot as plt
import torch


class TrainPipeline():
    def __init__(self, simulator, init_model=None,use_gpu=True):
        # —— 棋盘与游戏参数 ——
        # self.board_width = 6       # 棋盘宽度（列数）
        # self.board_height = 6      # 棋盘高度（行数）
        self.simulator = simulator
        self.board_width = self.simulator.size
        self.board_height = self.simulator.size

        # —— 训练相关超参数 ——
        self.learn_rate = 2e-3     # 基础学习率（会按 KL 自适应缩放）
        self.lr_multiplier = 1.0   # 学习率乘子：根据 KL 散度自适应调节
        self.temp = 1.0            # 温度系数（自对弈时用于策略抽样的平滑度）
        self.n_playout = 1000       # 每一步棋 MCTS 模拟次数（带策略-价值网络）
        self.c_puct = 5            # PUCT 探索系数（越大越鼓励探索）
        self.buffer_size = 10000   # 经验回放缓存容量
        self.batch_size = 512      # 每次更新的 mini-batch 样本数
        self.data_buffer = deque(maxlen=self.buffer_size)  # 自对弈数据缓存
        self.play_batch_size = 1   # 每次收集多少盘自对弈数据
        self.epochs = 5            # 每次更新对同一批数据迭代次数
        self.kl_targ = 0.05        # 目标 KL 散度（用于动态调学习率/早停）
        self.check_freq = 50       # 每隔多少个 batch 做一次对局评估
        self.game_batch_num = 1500 # 总训练批次数（外层循环）
        self.best_win_ratio = 0.0  # 历史最佳胜率（对纯 MCTS）

        # 纯 MCTS（无网络）对手的模拟次数，用于阶段性评估训练进度
        self.pure_mcts_playout_num = 1000

        if init_model:
            # 从已存在的策略-价值网络开始训练
            self.policy_value_net = PolicyValueNet(self.board_width,
                                                   self.board_height,
                                                   model_file=init_model,
                                                   use_gpu=True)
            if torch.cuda.is_available():
                print("CUDA is available! Using GPU.")
                print("Device name:", torch.cuda.get_device_name(0))
            else:
                print("CUDA is not available. Using CPU.")
            print("已加载模型")
        else:
            # 从随机初始化的策略-价值网络开始训练
            self.policy_value_net = PolicyValueNet(self.board_width,
                                                   self.board_height,
                                                   use_gpu=True)
            if torch.cuda.is_available():
                print("CUDA is available! Using GPU.")
                print("Device name:", torch.cuda.get_device_name(0))
            else:
                print("CUDA is not available. Using CPU.")
            print("新建模型")

        # 带策略-价值网络评估的 MCTS 玩家（用于自对弈与评估）
        self.mcts_player = MCTSPlayer(self.policy_value_net.policy_value_fn,
                                      c_puct=self.c_puct,
                                      n_playout=self.n_playout,
                                      is_selfplay=1)

        # >>> 新增：用于记录训练指标的数据列表
        self.kl_data = []
        self.loss_data = []
        self.entropy_data = []
        self.batches = []
        self.eval_points = []
        self.win_ratios = []

    def get_equi_data(self, play_data):
        """
        基于 Hex 规则的数据增强。
        只保留不会破坏边界目标的对称变换：
          - 180° 旋转
          - 水平翻转
          - 垂直翻转
        参数:
            play_data: 列表，每个元素是 (state, mcts_prob, winner_z)
        返回:
            扩展后的样本列表
        """
        extend_data = []
        H, W = self.board_height, self.board_width

        for state, mcts_prob, winner in play_data:
            # 原始
            extend_data.append((state, mcts_prob, winner))

            # --- 180° 旋转 ---
            equi_state = np.array([np.rot90(s, 2) for s in state])
            equi_mcts_prob = np.rot90(mcts_prob.reshape(H, W), 2).flatten()
            extend_data.append((equi_state, equi_mcts_prob, winner))

            # --- 水平翻转 ---
            equi_state = np.array([np.fliplr(s) for s in state])
            equi_mcts_prob = np.fliplr(mcts_prob.reshape(H, W)).flatten()
            extend_data.append((equi_state, equi_mcts_prob, winner))

            # --- 垂直翻转 ---
            equi_state = np.array([np.flipud(s) for s in state])
            equi_mcts_prob = np.flipud(mcts_prob.reshape(H, W)).flatten()
            extend_data.append((equi_state, equi_mcts_prob, winner))

        return extend_data

    def collect_selfplay_data(self, n_games=1):
        """收集自对弈数据（用于训练）。
        流程：调用 game.start_self_play 让带网络的 MCTS 玩家自我博弈，
        返回对局胜者与每一步 (state, mcts_prob, winner_z) 的轨迹。
        同时对采集到的样本做数据增强，并写入经验回放缓存。
        """
        for i in range(n_games):
            winner, play_data = self.simulator.start_self_play(self.mcts_player,
                                                          temp=self.temp)
            play_data = list(play_data)[:]
            self.episode_len = len(play_data)  # 当前对局的总步数
            # 数据增强
            play_data = self.get_equi_data(play_data)
            # 写入经验回放缓存（自动丢弃最旧的数据以控制上限）
            self.data_buffer.extend(play_data)

    def policy_update(self,current_batch_num):
        """对策略-价值网络执行一次参数更新。
        步骤：
        1) 从经验缓存随机采样一个 mini-batch；
        2) 前向计算得到旧分布 old_probs/旧估值 old_v；
        3) 迭代若干 epoch：反向传播更新参数，计算新分布与 KL 散度；
        4) 若 KL 明显偏离目标（> 4*kl_targ）则提前停止，避免过拟合/梯度爆炸；
        5) 根据 KL 的大小自适应缩放学习率乘子 lr_multiplier。
        返回：loss 与策略熵 entropy，便于监控训练状态。
        """
        mini_batch = random.sample(self.data_buffer, self.batch_size)
        state_batch = [data[0] for data in mini_batch]
        mcts_probs_batch = [data[1] for data in mini_batch]
        winner_batch = [data[2] for data in mini_batch]
        # 记录更新前的策略分布与价值，用于计算 KL / 解释方差
        old_probs, old_v = self.policy_value_net.policy_value(state_batch)
        for i in range(self.epochs):
            loss, entropy = self.policy_value_net.train_step(
                    state_batch,
                    mcts_probs_batch,
                    winner_batch,
                    self.learn_rate*self.lr_multiplier)
            new_probs, new_v = self.policy_value_net.policy_value(state_batch)
            # 平均 KL 散度：D_KL(old || new)
            kl = np.mean(np.sum(old_probs * (
                    np.log(old_probs + 1e-10) - np.log(new_probs + 1e-10)),
                    axis=1)
            )
            if kl > self.kl_targ * 4:  # 若 KL 明显发散则提前停止该 batch 的进一步迭代
                break
        # —— 按 KL 自适应调整学习率乘子 ——
        if kl > self.kl_targ * 2 and self.lr_multiplier > 0.1:
            self.lr_multiplier /= 1.1
        elif kl < self.kl_targ / 2 and self.lr_multiplier < 10:
            self.lr_multiplier *= 1.1

        # 解释方差（explained variance）：衡量价值头对回报的拟合程度，越接近 1 越好
        explained_var_old = (1 -
                             np.var(np.array(winner_batch) - old_v.flatten()) /
                             np.var(np.array(winner_batch)))
        explained_var_new = (1 -
                             np.var(np.array(winner_batch) - new_v.flatten()) /
                             np.var(np.array(winner_batch)))
        print(("kl:{:.5f},"
               "lr_multiplier:{:.3f},"
               "loss:{},"
               "entropy:{},"
               "explained_var_old:{:.3f},"
               "explained_var_new:{:.3f}"
               ).format(kl,
                        self.lr_multiplier,
                        loss,
                        entropy,
                        explained_var_old,
                        explained_var_new))
        # >>> 新增：记录训练指标
        self.batches.append(current_batch_num)
        self.kl_data.append(kl)
        self.loss_data.append(loss)
        self.entropy_data.append(entropy)
        return loss, entropy

    def policy_evaluate(self, n_games=10):
        """
        用纯 MCTS 玩家（不依赖网络）对当前训练好的策略进行评估。
        说明：仅用于监控训练进度，不作为最终强度结论。
        指标：胜率 = (网络方胜场 ) / 对局数。
        """
        current_mcts_player = MCTSPlayer(self.policy_value_net.policy_value_fn,
                                         c_puct=self.c_puct,
                                         n_playout=self.n_playout)
        pure_mcts_player = MCTS_Pure(c_puct=5,
                                     n_playout=self.pure_mcts_playout_num)
        win_cnt = defaultdict(int)  # 统计：1=先手胜, -1=后手胜, 0=平局
        net_wins = 0

        for i in range(n_games):
            if i % 2 == 0:
                # 网络方先手
                winner = self.simulator.start_play(current_mcts_player,
                                                   pure_mcts_player,
                                                   is_shown=0)
                if winner == BLACK_HEX:  # 先手胜
                    net_wins += 1
            else:
                # 网络方后手
                winner = self.simulator.start_play(pure_mcts_player,
                                                   current_mcts_player,
                                                   is_shown=0)
                if winner == WHITE_HEX:  # 后手胜
                    net_wins += 1
            win_cnt[winner] += 1

        win_ratio = net_wins / n_games
        print("num_playouts:{}, win: {}, lose: {}, tie: {}".format(
            self.pure_mcts_playout_num,
            net_wins, n_games - net_wins - win_cnt[0], win_cnt[0]))
        # >>> 新增：记录评估结果
        self.eval_points.append(self.batches[-1] if self.batches else 0)
        self.win_ratios.append(win_ratio)
        return win_ratio

    # --- 新增：绘制训练图表的方法 ---
    def plot_training_metrics(self):
        """
        绘制训练过程中的关键指标图表。
        Draws charts for key metrics during training.
        """
        # 设置图表风格为 'seaborn-v0_8'，看起来更专业
        # Set plot style to 'seaborn-v0_8' for a more professional look
        plt.style.use('seaborn-v0_8')

        # 配置中文字体，防止中文标签显示为方块
        # Configure Chinese font to prevent garbled characters
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者 'Heiti SC', 'WenQuanYi Zen Hei' 等
        plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

        # 创建一个更大的图表，包含3个子图
        # Create a larger figure with 3 subplots
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 12))
        fig.suptitle('AlphaZero Training Metrics (训练指标)', fontsize=20, y=0.95)

        # 1. 绘制 KL 散度和 Loss（损失）
        # 1. Plot KL Divergence and Loss
        ax1 = axes[0, 0]
        ax1.plot(self.batches, self.kl_data, color='#3498DB', linestyle='-', marker='o', markersize=4,
                 label='KL Divergence (KL散度)')
        ax1.plot(self.batches, self.loss_data, color='#E74C3C', linestyle='-', marker='s', markersize=4,
                 label='Total Loss (总损失)')
        ax1.axhline(y=self.kl_targ, color='#2ECC71', linestyle='--', linewidth=2, label='Target KL (目标KL)')
        ax1.set_title('Training Loss & KL Divergence (训练损失与KL散度)', fontsize=14)
        ax1.set_xlabel('Training Batches (训练批次)', fontsize=12)
        ax1.set_ylabel('Value', fontsize=12)
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)

        # 2. 绘制策略熵
        # 2. Plot Policy Entropy
        ax2 = axes[0, 1]
        ax2.plot(self.batches, self.entropy_data, color='#9B59B6', linestyle='-', marker='^', markersize=4,
                 label='Policy Entropy (策略熵)')
        ax2.set_title('Policy Entropy (策略熵)', fontsize=14)
        ax2.set_xlabel('Training Batches (训练批次)', fontsize=12)
        ax2.set_ylabel('Entropy Value (熵值)', fontsize=12)
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)

        # 3. 绘制对战胜率
        # 3. Plot Win Ratio
        ax3 = axes[1, 0]
        ax3.plot(self.eval_points, self.win_ratios, color='#F39C12', linestyle='-', marker='D', markersize=6,
                 label='Win Ratio vs Pure MCTS (对纯MCTS胜率)')
        ax3.set_title('Evaluation Win Ratio (评估胜率)', fontsize=14)
        ax3.set_xlabel('Training Batches (训练批次)', fontsize=12)
        ax3.set_ylabel('Win Ratio (胜率)', fontsize=12)
        ax3.set_ylim(0, 1.1)
        ax3.legend()
        ax3.grid(True, linestyle='--', alpha=0.6)

        # 隐藏第四个子图，使其更美观
        # Hide the fourth subplot for a cleaner look
        axes[1, 1].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        fig.savefig("training_metrics.png", dpi=300)
        plt.show()

    def run(self):
        """执行训练流水线。
        主循环：
        - 自对弈采样 -> 数据增强 -> 缓存；
        - 数据量满足 batch_size 后进行一次网络更新；
        - 每隔 check_freq 个 batch 对纯 MCTS 进行评估，并保存当前/最佳模型；
        - 若最佳胜率达到 100%，逐步提升纯 MCTS 的模拟次数，继续拉高评估强度。
        """
        try:
            for i in range(self.game_batch_num):
                self.collect_selfplay_data(self.play_batch_size)
                print("batch i:{}, episode_len:{}".format(
                        i+1, self.episode_len))
                if len(self.data_buffer) > self.batch_size:
                    loss, entropy = self.policy_update(i + 1)
                # 阶段性评估与模型持久化
                if (i+1) % self.check_freq == 0:
                    print("current self-play batch: {}".format(i+1))
                    win_ratio = self.policy_evaluate()
                    self.policy_value_net.save_model(f'./current_policy_size_{self.simulator.size}.model')
                    if win_ratio > self.best_win_ratio:
                        print("New best policy!!!!!!!!")
                        self.best_win_ratio = win_ratio
                        # 更新最佳模型
                        self.policy_value_net.save_model(f'./best_policy_size_{self.simulator.size}.model')
                        if (self.best_win_ratio == 1.0 and
                                self.pure_mcts_playout_num < 5000):
                            # 若已对当前纯 MCTS 难度稳定 100% 胜率，则提升对手强度
                            self.pure_mcts_playout_num += 1000
                            self.best_win_ratio = 0.0
        except KeyboardInterrupt:
            print('\n\rquit')

        finally:
            # >>> 最终绘制图表
            self.plot_training_metrics()


if __name__ == '__main__':
    simulator = HexSimulator(size=7)
    model_path = f'./current_policy_size_{simulator.size}.model'
    training_pipeline = TrainPipeline(simulator=simulator,use_gpu=True)
    training_pipeline.run()