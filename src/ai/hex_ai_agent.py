import sys
import os
from PyQt6.QtCore import QObject, QThread, pyqtSignal
import copy
# 确保项目根目录在 sys.path 中
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..')
sys.path.append(project_root)

# 导入 C++ AI 模块
module_path = os.path.join(current_dir, 'build', 'Release')
sys.path.append(module_path)
import hex_module

from src.alphaZero.mcts_alphaZero import MCTSPlayer
from src.alphaZero.policy_value_net_pytorch import PolicyValueNet# Pytorch 实现
from src.alphaZero.mcts_pure import MCTSPlayer as MCTSPlayerPure # Pytorch 实现


class AIWorker(QObject):
    """
    负责执行 AI 计算的 QObject 工作者。
    """
    finished = pyqtSignal(tuple)  # 计算结果（-1 表示错误）

    def __init__(self, board_size, board_state, current_player,ai_type,policy_value_net,simulator):
        super().__init__()
        self.board_size = board_size
        self.board_state = board_state
        self.current_player = current_player
        self.ai_type = ai_type  # 新增: AI 类型属性
        self.policy_value_net = policy_value_net
        self.simulator = simulator

    def run(self):
        """
        在子线程中执行耗时的 AI 计算。
        """
        try:
            best_pos = -1
            win_pro = -1.0
            max_apt = -1
            select_pro = -1.0
            if self.ai_type == 'mcts':
                hex_board = hex_module.CHEX(self.board_size, self.board_state.tolist())
                bestPos: int = hex_board.cMcts(self.current_player, 1)  # 1秒计算
                winPro: float = hex_board.display_best_node_win_pro()
                maxApt: int = hex_board.displayMaxAttempt()
                select_pro = winPro
            elif self.ai_type == 'alphazero':
                player = MCTSPlayer(self.policy_value_net.policy_value_fn,
                                         c_puct=5,
                                         n_playout=2000)
                bestPos,select_pro,maxApt = player.get_action(copy.deepcopy(self.simulator),
                                                   return_prob=1,
                                                   return_max_attempt=1)
                _, winPro = self.policy_value_net.policy_value_fn(self.simulator)
                winPro = winPro*100
                select_pro = max(select_pro) * 100
            elif self.ai_type == 'pmcts':
                player = MCTSPlayerPure(c_puct=5,
                                     n_playout=2000)
                bestPos,winPro,maxApt = player.get_action(copy.deepcopy(self.simulator),return_info=1)
                winPro = winPro*100
                select_pro = winPro
            else:
                raise ValueError("Invalid AI type provided.")

            # print(f"获胜概率: {winPro}")
            #self.main_window.statusBar().showMessage(self.winPro)
            result = (bestPos, winPro, maxApt, select_pro)
            self.finished.emit(result)
        except Exception as e:
            print(f"AIWorker 线程错误: {e}")
            self.finished.emit(-1)  # 发生错误时发送一个特殊值


class HexAIAgent(QObject):
    """
    负责管理 AI 落子逻辑的类，使用独立线程。
    """
    move_calculated = pyqtSignal(tuple)

    def __init__(self, main_window_instance):
        super().__init__()
        self.main_window = main_window_instance
        self.thread = None
        self.worker = None
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 2. 从当前目录向上两级（..），然后进入 alphaZero 目录
        self.size = self.main_window.simulator.size
        model_path = os.path.join(current_dir, '..', 'alphaZero', f'best_policy_size_{self.size}.model')
        self.policy_value_net = PolicyValueNet(self.size,
                                               self.size,
                                               model_file=model_path)

    def start_ai_move(self, ai_type):
        """
        在子线程中启动 AI 计算。
        """
        # 确保没有正在运行的线程
        if self.thread is not None and self.thread.isRunning():
            return

        self.main_window.statusBar().showMessage("AI 正在思考中...")

        # 创建工作者和线程
        self.thread = QThread()
        simulator = self.main_window.simulator
        self.worker = AIWorker(
            simulator.size,
            simulator.board,
            simulator.current_player,
            ai_type,  # 传入 ai_type 参数
            self.policy_value_net,
            self.main_window.simulator
        )
        # 将工作者移动到线程中
        self.worker.moveToThread(self.thread)

        # 连接信号与槽
        self.thread.started.connect(self.worker.run)  # 启动时运行
        self.worker.finished.connect(self.handle_ai_result)  # 处理结果
        self.worker.finished.connect(self.thread.quit)  # 结束线程
        self.worker.finished.connect(self.worker.deleteLater)  # 删除 worker
        self.thread.finished.connect(self.thread.deleteLater)  # 删除 thread
        self.thread.finished.connect(self.cleanup_thread)  # 清理引用

        # 启动线程
        self.thread.start()

    # def handle_ai_result(self, result: tuple):
    #     """
    #     处理从子线程返回的 AI 计算结果。
    #     此方法在主线程中运行。
    #     """
    #     best_move, win_pro, maxApt, select_pro = result  # 解包元组
    #
    #
    #     if best_move == -1:
    #         self.main_window.statusBar().showMessage("AI 计算失败。")
    #         return
    #
    #     simulator = self.main_window.simulator
    #
    #     # best_move
    #     row = best_move // simulator.size
    #     col = best_move % simulator.size
    #     ai_move_pos = (row, col)
    #
    #     # col_letter = chr(ord('A') + col)
    #     # print(f"获胜概率: {win_pro}, 最佳移动: {col_letter}{row + 1}")
    #     print(f"AI获胜概率: {win_pro:.2f}%, 最佳移动: {chr(ord('A') + col)}{row+1} "
    #           f"选择概率: {select_pro:.2f}%, 模拟次数：{maxApt}.")
    #
    #     if simulator.execute_turn(ai_move_pos):
    #         self.main_window.board_widget.set_last_turn(ai_move_pos)
    #         self.main_window.update_ui_for_new_turn()
    #         self.main_window.stone_sound.play()
    #         #self.main_window.simulator.winPro = win_pro
    #         self.main_window.statusBar().showMessage(f"AI获胜概率: {win_pro:.2f}%, 最佳移动: {chr(ord('A') + col)}{row+1} "
    #           f"选择概率: {select_pro:.2f}%, 模拟次数：{maxApt}.")
    #         self.main_window.status_label.repaint()  # 立即重绘标签
    #         if simulator.game_over:
    #             self.main_window.show_game_over_message()
    #         else:
    #             # 检查是否需要连续启动下一个 AI 回合
    #             if self.main_window.is_ai_turn():
    #                 self.main_window.start_ai_turn()

    def handle_ai_result(self, result: tuple):
        """
        处理从子线程返回的 AI 计算结果。
        此方法在主线程中运行。
        """
        best_move, win_pro, maxApt, select_pro = result  # 解包元组

        if best_move == -1:
            self.main_window.statusBar().showMessage("AI 计算失败。")
            # 即使计算失败也发送信号，方便主窗口处理
            self.move_calculated.emit((-1, win_pro, maxApt, select_pro))
            return

        # simulator = self.main_window.simulator
        # row = best_move // simulator.size
        # col = best_move % simulator.size
        # ai_move_pos = (row, col)

        # 只发送计算结果，不做任何其他处理
        self.move_calculated.emit((best_move, win_pro, maxApt, select_pro))

    def cleanup_thread(self):
        """线程结束后清理引用"""
        self.thread = None
        self.worker = None
