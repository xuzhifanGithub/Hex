# -*- coding: utf-8 -*-
"""
使用 PyTorch 实现的策略-价值网络 (policyValueNet)
兼容最新 PyTorch 版本 (>=1.10)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np


def set_learning_rate(optimizer, lr):
    """将学习率设置为给定的值"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


class Net(nn.Module):
    """策略-价值网络模块"""
    def __init__(self, board_width, board_height):
        super(Net, self).__init__()

        self.board_width = board_width
        self.board_height = board_height
        # 公共卷积层
        self.conv1 = nn.Conv2d(4, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        # 动作策略层
        self.act_conv1 = nn.Conv2d(128, 4, kernel_size=1)
        self.act_fc1 = nn.Linear(4*board_width*board_height,
                                 board_width*board_height)
        # 状态价值层
        self.val_conv1 = nn.Conv2d(128, 2, kernel_size=1)
        self.val_fc1 = nn.Linear(2*board_width*board_height, 64)
        self.val_fc2 = nn.Linear(64, 1)

    def forward(self, state_input):
        # 公共层
        x = F.relu(self.conv1(state_input))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        # 动作策略分支
        x_act = F.relu(self.act_conv1(x))
        x_act = x_act.view(-1, 4*self.board_width*self.board_height)
        x_act = F.log_softmax(self.act_fc1(x_act), dim=1)  # ✅ 指定 dim
        # 状态价值分支
        x_val = F.relu(self.val_conv1(x))
        x_val = x_val.view(-1, 2*self.board_width*self.board_height)
        x_val = F.relu(self.val_fc1(x_val))
        x_val = torch.tanh(self.val_fc2(x_val))  # ✅ 用 torch.tanh
        return x_act, x_val


class PolicyValueNet():
    """策略-价值网络封装类"""
    def __init__(self, board_width, board_height,
                 model_file=None, use_gpu=False):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.board_width = board_width
        self.board_height = board_height
        self.l2_const = 1e-4  # L2 正则化系数

        # 策略-价值网络
        self.policy_value_net = Net(board_width, board_height).to(self.device)
        self.optimizer = optim.Adam(self.policy_value_net.parameters(),
                                    weight_decay=self.l2_const)

        if model_file:
            net_params = torch.load(model_file, map_location=self.device)
            self.policy_value_net.load_state_dict(net_params)

    def policy_value(self, state_batch):
        """
        输入: 一批状态
        输出: 一批动作概率和状态价值
        """
        state_batch = np.array(state_batch)  # 将列表转换为一个大的 NumPy 数组
        state_batch = torch.from_numpy(state_batch).float().to(self.device)  # 从 NumPy 数组创建张量
        # state_batch = torch.tensor(state_batch, dtype=torch.float32, device=self.device)
        log_act_probs, value = self.policy_value_net(state_batch)
        act_probs = np.exp(log_act_probs.detach().cpu().numpy())
        return act_probs, value.detach().cpu().numpy()



    def policy_value_fn(self, simulator):
        """
        输入: 棋盘
        输出: 每个可用动作对应的 (动作, 概率) 列表，以及该局面的分数
        """
        legal_positions = simulator.get_valid_moves()
        current_state = np.ascontiguousarray(simulator.current_state().reshape(
                -1, 4, self.board_width, self.board_height))
        current_state = torch.from_numpy(current_state).float().to(self.device)
        log_act_probs, value = self.policy_value_net(current_state)
        act_probs = np.exp(log_act_probs.detach().cpu().numpy().flatten())
        value = value.detach().cpu().numpy()[0][0]
        #act_probs = zip(legal_positions, act_probs[legal_positions])

        act_probs_list = []
        for action_coords in legal_positions:
            # 假设 action_coords 是一个元组 (row, col)
            row, col = action_coords
            action_1d_index = row * self.board_width + col
            # 使用一维索引来访问 act_probs 数组
            act_probs_list.append((action_1d_index, act_probs[action_1d_index].item()))
        return act_probs_list, value



    def train_step(self, state_batch, mcts_probs, winner_batch, lr):
        """执行一次训练步骤"""
        state_batch = np.array(state_batch)  # 将列表转换为一个大的 NumPy 数组
        state_batch = torch.from_numpy(state_batch).float().to(self.device)  # 从 NumPy 数组创建张量
        mcts_probs = np.array(mcts_probs)
        mcts_probs = torch.from_numpy(mcts_probs).float().to(self.device)
        winner_batch = np.array(winner_batch)
        winner_batch = torch.from_numpy(winner_batch).float().to(self.device)

        # state_batch = torch.tensor(state_batch, dtype=torch.float32, device=self.device)
        #mcts_probs = torch.tensor(mcts_probs, dtype=torch.float32, device=self.device)
        #winner_batch = torch.tensor(winner_batch, dtype=torch.float32, device=self.device)

        # 梯度清零
        self.optimizer.zero_grad()
        # 设置学习率
        set_learning_rate(self.optimizer, lr)

        # 前向传播
        log_act_probs, value = self.policy_value_net(state_batch)
        # 定义损失函数: (z - v)^2 - π^T * log(p) + c||θ||^2
        value_loss = F.mse_loss(value.view(-1), winner_batch)
        policy_loss = -torch.mean(torch.sum(mcts_probs * log_act_probs, dim=1))
        loss = value_loss + policy_loss
        # 反向传播和更新参数
        loss.backward()
        self.optimizer.step()
        # 计算策略熵，仅用于监控
        entropy = -torch.mean(torch.sum(torch.exp(log_act_probs) * log_act_probs, dim=1))
        return loss.item(), entropy.item()  # ✅ 用 item()

    def get_policy_param(self):
        """获取网络参数"""
        net_params = self.policy_value_net.state_dict()
        return net_params

    def save_model(self, model_file):
        """ 将模型参数保存到文件 """
        net_params = self.get_policy_param()  # 获取模型参数
        torch.save(net_params, model_file)
