import sys
import os
from PyQt6.QtWidgets import (QMainWindow, QWidget, QMessageBox, QVBoxLayout, QPushButton, QLabel,
                             QHBoxLayout, QApplication, QMenu)
from PyQt6.QtGui import QFont, QIcon, QAction, QActionGroup
from PyQt6.QtCore import Qt, QUrl, QTimer, QObject, QThread

from PyQt6.QtMultimedia import QSoundEffect

# 获取当前脚本的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '..', '..')
# 将项目的根目录添加到 sys.path
sys.path.append(project_root)
from src.core.hexSimulator import HexSimulator, WHITE_HEX, BLACK_HEX
from src.gui.hexBoard_widget import BoardWidget

# 导入 AI 模块，请确保路径正确
module_path = os.path.join(current_dir, '..', 'ai', 'src', 'build', 'Release')
sys.path.append(module_path)
import hex_module

# 导入新的 HexAIAgent 类
from src.ai.hex_ai_agent import HexAIAgent


class HexMainWindow(QMainWindow):
    """
    Hex 棋游戏主窗口。
    """
    # 定义玩家类型常量
    PLAYER_TYPE_HUMAN = 'human'
    PLAYER_TYPE_AI_MCTS = 'mcts'
    PLAYER_TYPE_AI_ALPHAZERO = 'alphazero'
    PLAYER_TYPE_AI_PMCTS = 'pmcts'  # 新增 Minimax AI 类型
    PLAYER_TYPE_AI_PPO = 'PPO'  # 新增 Minimax AI 类型

    def __init__(self, simulator: HexSimulator = None):
        super().__init__()
        self.simulator = simulator
        # 新增状态变量，记录红方和蓝方各自的玩家类型，默认都为人类玩家
        self.player_modes = {
            'red': self.PLAYER_TYPE_HUMAN,
            'blue': self.PLAYER_TYPE_HUMAN
        }
        self.ai_agent = HexAIAgent(self)  # 实例化 AI 代理
        self.ai_agent.move_calculated.connect(self.handle_ai_move)  # 连接新信号
        self.setup_sound()
        self.init_ui()
        self.update_ui_for_new_turn()  # 首次启动时更新 UI

    def init_ui(self):
        """初始化主窗口的用户界面布局和控件。"""
        self.setWindowTitle("Hex 棋")
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_h_layout = QHBoxLayout(central_widget)

        self.left_controls_panel = QWidget()
        left_v_layout = QVBoxLayout(self.left_controls_panel)
        self.left_controls_panel.setFixedWidth(220)

        self.pause_button = QPushButton("暂停")
        self.pause_button.setVisible(False)
        left_v_layout.addWidget(self.pause_button)

        left_v_layout.addStretch(1)

        self.status_label = QLabel("欢迎！")
        font = QFont("Helvetica", 14)  # 使用更现代的字体和更大的字号
        font.setBold(True)
        self.status_label.setFont(font)
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)  # 文本居中
        left_v_layout.addWidget(self.status_label, stretch=5)
        left_v_layout.addStretch(1)

        right_board_panel = QWidget()
        right_v_layout = QVBoxLayout(right_board_panel)
        self.board_widget = BoardWidget(self.simulator)
        # 修正信号连接以匹配信号签名
        self.board_widget.turn_made.connect(self.on_turn_made)
        right_v_layout.addWidget(self.board_widget)

        main_h_layout.addWidget(right_board_panel)
        main_h_layout.addWidget(self.left_controls_panel)

        self.create_menus()
        self.statusBar().showMessage("欢迎来到 Hex 棋！", 3000)
        self.adjustSize()

    def create_menus(self):
        """创建顶部菜单栏，并使其更美观、更具功能性。"""
        menu_bar = self.menuBar()

        # --- 游戏菜单 ---
        game_menu = menu_bar.addMenu("游戏(&G)")

        # 新游戏子菜单
        new_game_action = QAction("新游戏", self)
        new_game_action.triggered.connect(self.start_new_game)
        new_game_action.setShortcut("Ctrl+N")
        game_menu.addAction(new_game_action)

        game_menu.addSeparator()

        # --- 新增：红方玩家类型子菜单 ---
        red_player_menu = QMenu("红方", self)
        red_player_group = QActionGroup(self)
        red_player_group.setExclusive(True)

        self.red_human_action = QAction("人类", self, checkable=True)
        self.red_human_action.setChecked(True)
        self.red_human_action.triggered.connect(lambda: self.set_player_mode(BLACK_HEX, self.PLAYER_TYPE_HUMAN))
        red_player_group.addAction(self.red_human_action)
        red_player_menu.addAction(self.red_human_action)

        red_ai_menu = QMenu("AI", self)
        red_ai_mcts_action = QAction("MCTS(c++)", self, checkable=True)
        red_ai_mcts_action.triggered.connect(lambda: self.set_player_mode(BLACK_HEX, self.PLAYER_TYPE_AI_MCTS))
        red_player_group.addAction(red_ai_mcts_action)
        red_ai_menu.addAction(red_ai_mcts_action)
        # 新增 AlphaZero 菜单项
        red_ai_alphazero_action = QAction("AlphaZero", self, checkable=True)
        red_ai_alphazero_action.triggered.connect(
            lambda: self.set_player_mode(BLACK_HEX, self.PLAYER_TYPE_AI_ALPHAZERO))
        red_player_group.addAction(red_ai_alphazero_action)
        red_ai_menu.addAction(red_ai_alphazero_action)
        # 新增 pmcts 菜单项
        red_ai_pmcts_action = QAction("MCTS(python)", self, checkable=True)
        red_ai_pmcts_action.triggered.connect(
            lambda: self.set_player_mode(BLACK_HEX, self.PLAYER_TYPE_AI_PMCTS))
        red_player_group.addAction(red_ai_pmcts_action)
        red_ai_menu.addAction(red_ai_pmcts_action)

        red_player_menu.addMenu(red_ai_menu)
        game_menu.addMenu(red_player_menu)

        # --- 新增：蓝方玩家类型子菜单 ---
        blue_player_menu = QMenu("蓝方", self)
        blue_player_group = QActionGroup(self)
        blue_player_group.setExclusive(True)

        self.blue_human_action = QAction("人类", self, checkable=True)
        self.blue_human_action.setChecked(True)
        self.blue_human_action.triggered.connect(lambda: self.set_player_mode(WHITE_HEX, self.PLAYER_TYPE_HUMAN))
        blue_player_group.addAction(self.blue_human_action)
        blue_player_menu.addAction(self.blue_human_action)

        blue_ai_menu = QMenu("AI", self)
        blue_ai_mcts_action = QAction("MCTS", self, checkable=True)
        blue_ai_mcts_action.triggered.connect(lambda: self.set_player_mode(WHITE_HEX, self.PLAYER_TYPE_AI_MCTS))
        blue_player_group.addAction(blue_ai_mcts_action)
        blue_ai_menu.addAction(blue_ai_mcts_action)
        # 新增 AlphaZero 菜单项
        blue_ai_alphazero_action = QAction("AlphaZero", self, checkable=True)
        blue_ai_alphazero_action.triggered.connect(
            lambda: self.set_player_mode(WHITE_HEX, self.PLAYER_TYPE_AI_ALPHAZERO))
        blue_player_group.addAction(blue_ai_alphazero_action)
        blue_ai_menu.addAction(blue_ai_alphazero_action)
        # 新增 pmcts 菜单项
        blue_ai_pmcts_action = QAction("MCTS(python)", self, checkable=True)
        blue_ai_pmcts_action.triggered.connect(
            lambda: self.set_player_mode(WHITE_HEX, self.PLAYER_TYPE_AI_PMCTS))
        blue_player_group.addAction(blue_ai_pmcts_action)
        blue_ai_menu.addAction(blue_ai_pmcts_action)

        blue_player_menu.addMenu(blue_ai_menu)
        game_menu.addMenu(blue_player_menu)

        game_menu.addSeparator()

        self.undo_action = QAction("悔棋", self)
        self.undo_action.triggered.connect(self.undo_move)
        self.undo_action.setShortcut("Ctrl+Z")
        game_menu.addAction(self.undo_action)

        self.resign_action = QAction("认输", self)
        self.resign_action.setShortcut("Ctrl+R")
        self.resign_action.triggered.connect(self.resign_game)
        game_menu.addAction(self.resign_action)

        game_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.triggered.connect(self.close)
        exit_action.setShortcut("Ctrl+Q")
        game_menu.addAction(exit_action)

        # --- 设置菜单 ---
        settings_menu = menu_bar.addMenu("设置(&S)")
        self.show_coords_action = QAction("显示坐标", self, checkable=True)
        self.show_coords_action.setChecked(False)  # 默认不显示
        self.show_coords_action.triggered.connect(self.toggle_coordinates)
        self.show_coords_action.setShortcut("Ctrl+C")
        settings_menu.addAction(self.show_coords_action)

    def toggle_coordinates(self, checked):
        """
        处理“显示坐标”菜单项的切换。
        """
        self.board_widget.show_coordinates = checked
        self.board_widget.update()

    def setup_sound(self):
        """初始化音效。"""
        self.stone_sound = QSoundEffect(self)
        sound_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'sounds', 'Stone.wav')
        if os.path.exists(sound_path):
            self.stone_sound.setSource(QUrl.fromLocalFile(sound_path))
        else:
            print(f"警告: 音效文件 '{sound_path}' 不存在。")

    def set_player_mode(self, side, player_type):
        """
        设置某一边的玩家类型。
        """
        if side == BLACK_HEX:
            self.player_modes['red'] = player_type
            side_text = "红方"
        else:
            self.player_modes['blue'] = player_type
            side_text = "蓝方"

        if player_type == self.PLAYER_TYPE_HUMAN:
            mode_text = "人类"
        else:
            mode_text = "AI"

        self.statusBar().showMessage(f"已将 {side_text} 设置为 {mode_text} 玩家。", 3000)

        if self.simulator.game_over:
            self.show_game_over_message()
        else:
            # 检查是否需要触发 AI 下棋
            if self.is_ai_turn():
                # 这里调用新的AI下棋方法
                self.start_ai_turn()

    def is_ai_turn(self):
        """
        判断当前回合是否轮到 AI 下棋。
        """
        current_player = self.simulator.current_player
        # 获取当前玩家对应的模式
        if current_player == BLACK_HEX:
            current_mode = self.player_modes['red']
        else:
            current_mode = self.player_modes['blue']

        # 如果模式不是“人类”，则认为是 AI
        return current_mode != self.PLAYER_TYPE_HUMAN



    def on_turn_made(self, move_pos):
        """
        处理玩家的落子操作。
        """
        if self.simulator.game_over or not self.board_widget.interactive:
            return

        # 如果当前回合是 AI，忽略人类点击
        if self.is_ai_turn():
            return

        if self.simulator.execute_turn(move_pos):
            self.board_widget.set_last_turn(move_pos)
            self.stone_sound.play()

            # 在执行AI逻辑前，先刷新UI以显示人类的落子
            self.update_ui_for_new_turn()

            if self.simulator.game_over:
                self.show_game_over_message()
            else:
                # 玩家落子后，检查是否轮到 AI 下棋
                if self.is_ai_turn():
                    self.start_ai_turn()

    def start_ai_turn(self):
        """
        启动AI回合，带有视觉反馈。
        """
        # 在AI思考前，改变状态栏提示
        self.status_label.setText("AI 正在思考...")
        self.board_widget.set_interactive(False)  # <--- 禁用交互
        # 确保状态标签立即更新，避免阻塞
        self.board_widget.repaint()

        QTimer.singleShot(0, self.execute_ai_move)

    def handle_ai_move(self, result: tuple):
        """
        处理AI计算出的最佳移动，执行下棋并更新UI。
        """
        best_move, win_pro, maxApt, select_pro = result

        if best_move == -1:
            self.statusBar().showMessage("AI 计算失败。")
            return

        # 将一维索引转换为二维坐标
        row = best_move // self.simulator.size
        col = best_move % self.simulator.size
        ai_move_pos = (row, col)

        print(f"AI获胜概率: {win_pro:.2f}%, 最佳移动: {chr(ord('A') + col)}{row + 1} "
              f"选择概率: {select_pro:.2f}%, 模拟次数：{maxApt}.")

        if self.simulator.execute_turn(ai_move_pos):
            self.board_widget.set_last_turn(ai_move_pos)
            self.update_ui_for_new_turn()
            self.stone_sound.play()
            self.statusBar().showMessage(f"AI获胜概率: {win_pro:.2f}%, 最佳移动: {chr(ord('A') + col)}{row + 1} "
                                         f"选择概率: {select_pro:.2f}%, 模拟次数：{maxApt}.")

            if self.simulator.game_over:
                self.show_game_over_message()
                self.board_widget.set_interactive(True)  # <--- 禁用交互
            else:
                self.board_widget.set_interactive(True)  # <--- 禁用交互
                # 如果下一个玩家也是 AI，则自动开始下一个回合
                if self.is_ai_turn():
                    QTimer.singleShot(100, self.start_ai_turn)


    def execute_ai_move(self):
        """
        执行AI的下棋操作。
        """
        current_player_mode = self.player_modes['red'] if self.simulator.current_player == BLACK_HEX else \
        self.player_modes['blue']

        # 确保当前玩家是AI
        if current_player_mode == self.PLAYER_TYPE_AI_MCTS:
            self.ai_agent.start_ai_move('mcts')
        elif current_player_mode == self.PLAYER_TYPE_AI_ALPHAZERO:
            self.ai_agent.start_ai_move('alphazero')
        elif current_player_mode == self.PLAYER_TYPE_AI_PMCTS:  # 新增的判断逻辑
            self.ai_agent.start_ai_move('pmcts')  #
        else:
            # 默认调用现有方法，或者抛出错误
            print('error!')
            self.ai_agent.start_ai_move()


    def update_ui_for_new_turn(self):
        """
        更新UI以反映当前的游戏状态。
        """
        # self.board_widget.valid_moves = self.simulator.get_valid_moves()
        self.board_widget.update()
        if self.simulator.current_player == BLACK_HEX:
            self.status_label.setText("轮到 红棋 落子。")
        else:
            self.status_label.setText("轮到 蓝棋 落子。")

        # 检查游戏是否已经结束
        if self.simulator.game_over:
            return

    def show_game_over_message(self):
        """
        显示游戏结束消息。
        """
        winner_text = "红棋" if self.simulator.winner == BLACK_HEX else "蓝棋"
        QMessageBox.information(self, "游戏结束", f"游戏结束！{winner_text} 获胜！")

    def start_new_game(self):
        """
        开始一局新游戏。
        """
        reply = QMessageBox.question(
            self,
            '确认开始新游戏',
            '确定要开始一局新游戏吗？当前游戏进度将会丢失。',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.simulator.reset()
        self.board_widget.interactive = True
        self.board_widget.reset_selection()
        self.board_widget.set_last_turn(None)
        self.board_widget.reset_selection()

        # 将玩家模式重置为人类
        self.player_modes['red'] = self.PLAYER_TYPE_HUMAN
        self.player_modes['blue'] = self.PLAYER_TYPE_HUMAN
        # 更新菜单选项的选中状态
        self.red_human_action.setChecked(True)
        self.blue_human_action.setChecked(True)

        self.update_ui_for_new_turn()

        # 检查是否轮到 AI 先手，如果是则触发AI下棋
        if self.is_ai_turn():
            self.start_ai_turn()

    def undo_move(self):
        """
        悔棋操作。
        如果当前对战双方有 AI，悔棋操作需要连续悔掉两步。
        """
        # 判断双方是否都是人类玩家
        is_human_vs_human = (self.player_modes['red'] == self.PLAYER_TYPE_HUMAN and
                             self.player_modes['blue'] == self.PLAYER_TYPE_HUMAN)

        success, new_last_move = self.simulator.undo()

        # 如果不是人类 vs 人类，则再悔一步，以跳过 AI 的回合
        if success and not is_human_vs_human:
            success, new_last_move = self.simulator.undo()

        if success:
            self.board_widget.reset_selection()
            self.board_widget.set_last_turn(new_last_move)
            self.update_ui_for_new_turn()
            self.statusBar().showMessage("已悔棋。")
        else:
            self.statusBar().showMessage("无法悔棋，已是开局状态。")

    def resign_game(self):
        """
        处理认输操作，直接判定当前玩家为输家。
        """
        if not self.simulator.game_over:
            if len(self.simulator.history) <= 1:
                QMessageBox.warning(self, "警告", "游戏开始前不能认输。")
                return

            self.simulator.winner = BLACK_HEX if self.simulator.current_player == WHITE_HEX else WHITE_HEX
            self.simulator.game_over = True
            self.update_ui_for_new_turn()
            self.show_game_over_message()
            self.statusBar().showMessage("当前玩家已认输。")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    try:
        simulator = HexSimulator(size=7)
        main_window = HexMainWindow(simulator)
        main_window.show()
        sys.exit(app.exec())
    except Exception as e:
        print(f"应用程序错误: {e}")
        import traceback

        traceback.print_exc()
