# src/gui/board_widget.py

from __future__ import annotations
import math

from PyQt6.QtWidgets import QWidget
from PyQt6.QtGui import (QPainter, QPixmap, QColor, QFont, QPen, QPolygon,
                         QPainterPath, QRadialGradient, QBrush)
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QRect, QPointF, pyqtProperty, QRectF
from src.core.hexSimulator import BLACK_HEX, WHITE_HEX, EMPTY

# 定义游戏操作的各个阶段（状态）
AWAITING_PIECE_SELECTION = 0


class BoardWidget(QWidget):
    """
    海克斯棋棋盘控件。
    """
    turn_made = pyqtSignal(tuple, tuple)
    game_over_signal = pyqtSignal(str)

    def __init__(self, simulator, parent=None):
        """
        初始化棋盘控件。
        """
        super().__init__(parent)
        self.simulator = simulator

        self.grid_size = 30
        self.gap_width = 4
        self.piece_radius = int(self.grid_size * 0.5)
        # Added a new variable for the indicator's radius
        self.last_turn_indicator_radius = int(self.piece_radius * 0.6)

        self.margin = 40
        self.board_dim = simulator.size

        self.hex_width = self.grid_size * math.sqrt(3)
        self.hex_height = self.grid_size * 2
        self.row_offset_x = self.hex_width / 2

        board_pixel_size_x = (self.board_dim - 1) * self.hex_width + self.hex_width + \
                             (self.board_dim - 1) * self.row_offset_x + 2 * self.margin
        board_pixel_size_y = (self.board_dim - 1) * (self.grid_size * 1.5) + self.hex_height + 2 * self.margin

        self.setFixedSize(int(board_pixel_size_x), int(board_pixel_size_y))

        self.setMouseTracking(True)

        self.game_phase = AWAITING_PIECE_SELECTION
        self.valid_moves = []
        self.last_turn = None
        self.selected_piece_pos = None
        self.hidden_pieces = set()

        self.hovered_piece_pos = None

        self.show_coordinates = False  # 添加新变量

        self.setMouseTracking(True)  # 启用鼠标跟踪
        self.interactive = True  # 新增一个标志来控制交互

    def set_interactive(self, enabled):
        """控制棋盘是否响应用户交互。"""
        self.interactive = enabled
        self.update()  # 立即更新UI以反映状态变化

    def paintEvent(self, event: "QPaintEvent"):
        """ 完整绘图事件。 """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        self.draw_board_grid(painter)

        # 改进后的绘图逻辑：
        # 1. 先遍历并绘制所有棋盘上已有的棋子
        for r in range(self.board_dim):
            for c in range(self.board_dim):
                piece = self.simulator.board[r, c]
                if piece != EMPTY:
                    is_last_turn = self.last_turn and (r, c) == self.last_turn
                    self.draw_piece_with_shape(painter, r, c, piece, is_last_turn=is_last_turn)

        # 2. 再单独绘制悬停位置的“幽灵棋子”作为上层覆盖
        if self.hovered_piece_pos and self.simulator.board[
            self.hovered_piece_pos[0], self.hovered_piece_pos[1]] == EMPTY:
            self.draw_piece_with_shape(painter, self.hovered_piece_pos[0], self.hovered_piece_pos[1],
                                       self.simulator.current_player, is_hovered=True)

        if self.show_coordinates:
            self.draw_coordinates(painter)

    def draw_coordinates(self, painter: QPainter):
        """
        在每个六边形上绘制带有描边的坐标，提升视觉效果。
        """
        # 使用更现代、易读的字体，并增大字号
        font = QFont("Arial", 9, QFont.Weight.Bold)
        #font = QFont("Times New Roman", 9, QFont.Weight.Bold)
        painter.setFont(font)

        for r in range(self.board_dim):
            for c in range(self.board_dim):
                center = self.get_coord_from_row_col(r, c)
                col_char = chr(ord('A') + c)
                row_num = r + 1
                coord_text = f"{col_char}{row_num}"

                # 统一文本的绘制区域
                text_rect = QRectF(center.x() - self.grid_size,
                                   center.y() - self.grid_size,
                                   self.grid_size * 2,
                                   self.grid_size * 2)

                piece = self.simulator.board[r, c]

                if piece != EMPTY:
                    # 绘制黑色的描边（底层）
                    painter.setPen(QPen(QColor(0, 0, 0, 180), 1.5))  # 半透明黑色，粗细1.5
                    painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, coord_text)

                    # 绘制白色的主体文字（上层）
                    painter.setPen(QColor(255, 255, 0))  # 纯白色
                    painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, coord_text)
                else:
                    # 空位使用半透明黑色，看起来更柔和
                    painter.setPen(QColor(0, 0, 0, 150))
                    painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, coord_text)

    def draw_piece_with_shape(self, painter: QPainter, r: int, c: int, piece: int, is_hovered: bool = False,
                              is_last_turn: bool = False):
        """
        根据棋子的类型和位置绘制棋子。
        """
        center = self.get_coord_from_row_col(r, c)

        # 绘制高亮光晕效果 (仅在悬停时)
        if is_hovered:
            glow_radius = self.grid_size * 1
            current_player = self.simulator.current_player
            # center_color = QColor(120, 226, 241, 143)
            # edge_color = QColor(255, 255, 0, 0)
            center_color = QColor(20, 226, 241, 143)
            edge_color = QColor(255, 255, 0, 0)
            if current_player == WHITE_HEX:
                center_color = QColor(51, 210, 106, 143)
                edge_color = QColor(255, 0, 0, 0)

            painter.setPen(Qt.PenStyle.NoPen)
            gradient = QRadialGradient(QPointF(center), glow_radius)
            gradient.setColorAt(0.2, center_color)
            gradient.setColorAt(1.0, edge_color)
            painter.setBrush(QBrush(gradient))
            highlight_hexagon = self.create_hexagon_polygon(center, self.grid_size - self.gap_width // 2)
            painter.drawPolygon(highlight_hexagon)

        # 绘制棋子本身
        radius = self.piece_radius
        shadow_offset = 3
        shadow_color = QColor(0, 0, 0, 70)
        shadow_center = center + QPoint(shadow_offset, shadow_offset)
        painter.setBrush(shadow_color)
        painter.setPen(Qt.PenStyle.NoPen)

        # 绘制阴影 (使用圆形棋子)
        if piece in [WHITE_HEX, BLACK_HEX]:
            painter.drawEllipse(shadow_center, radius, radius)

        # 绘制棋子 (使用圆形棋子)
        if piece == WHITE_HEX:
            painter.setPen(QPen(QColor("blue"), 2))
            painter.setBrush(QColor("#FFFFFF"))
            painter.setBrush(QColor("blue"))
            painter.drawEllipse(center, radius, radius)
        elif piece == BLACK_HEX:
            painter.setPen(QPen(QColor("red"), 2))
            painter.setBrush(QColor("#333333"))
            painter.setBrush(QColor("red"))
            painter.drawEllipse(center, radius, radius)

        # 绘制上一步落子指示器 (小圆圈)
        if is_last_turn:
            overlay_radius = self.last_turn_indicator_radius
            # 颜色与棋子颜色相反
            pen_color = QColor("white") if piece == BLACK_HEX else QColor("black")
            pen_color = QColor("white")
            pen = QPen(pen_color, 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, overlay_radius, overlay_radius)

    def mousePressEvent(self, event: "QMouseEvent"):
        """处理用户的鼠标点击事件，驱动游戏状态机。"""
        if not self.interactive:
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        row, col = self.get_row_col_from_coord(event.pos().x(), event.pos().y())
        if row is None or col is None:
            self.reset_selection()
            return

        if self.game_phase == AWAITING_PIECE_SELECTION:
            if (row, col) in self.simulator.get_valid_moves():
                self.selected_piece_pos = (row, col)
                # 触发落子信号
                self.turn_made.emit(self.selected_piece_pos, (row, col))
                # 立即清除悬停状态
                self.hovered_piece_pos = None
            else:
                return

    def mouseMoveEvent(self, event: "QMouseEvent"):
        """当鼠标在控件上移动时调用，用于更新悬停状态。"""
        # 优化：在禁用交互时，立即清除悬停状态并返回
        if not self.interactive:
            if self.hovered_piece_pos:
                self.hovered_piece_pos = None
                self.update()
            return

        old_hover_piece = self.hovered_piece_pos
        self.hovered_piece_pos = None

        row, col = self.get_row_col_from_coord(event.pos().x(), event.pos().y())

        if row is not None and col is not None:
            if (row, col) in self.simulator.get_valid_moves():
                self.hovered_piece_pos = (row, col)

        if old_hover_piece != self.hovered_piece_pos:
            self.update()

    def leaveEvent(self, event):
        """当鼠标离开控件时，清除所有悬停效果。"""
        if self.hovered_piece_pos:
            self.hovered_piece_pos = None
            self.update()
        super().leaveEvent(event)

    def set_last_turn(self, turn_details: tuple | None):
        """
        设置上一步棋的细节，用于绘制指示器。
        :param turn_details: 一个包含(r, c)的元组，或None。
        """
        self.last_turn = turn_details
        self.update()

    def reset_selection(self):
        """重置所有选择状态。"""
        self.game_phase = AWAITING_PIECE_SELECTION
        self.valid_moves = []
        self.update()

    def create_hexagon_polygon(self, center: QPoint, radius: float) -> QPolygon:
        """
        创建一个六边形的QPolygon对象，左右边是垂直的样式。
        """
        points = []
        for i in range(6):
            angle_deg = 60 * i + 30
            angle_rad = math.radians(angle_deg)
            x = center.x() + radius * math.cos(angle_rad)
            y = center.y() + radius * math.sin(angle_rad)
            points.append(QPoint(int(x), int(y)))
        return QPolygon(points)

    def draw_board_grid(self, painter: QPainter):
        """
        绘制棋盘网格背景和边界高亮。
        """
        painter.fillRect(self.rect(), QColor("#D0D0D0"))
        shadow_offset = 3
        shadow_color = QColor(0, 0, 0, 50)
        base_tile_radius = self.grid_size - self.gap_width // 2

        blue_pen = QPen(QColor("#2222B8"), 3, Qt.PenStyle.SolidLine)
        red_pen = QPen(QColor("#B82222"), 3, Qt.PenStyle.SolidLine)
        # red_pen = QPen(QColor("black"), 3, Qt.PenStyle.SolidLine)
        # blue_pen = QPen(QColor("white"), 3, Qt.PenStyle.SolidLine)

        for r in range(self.board_dim):
            for c in range(self.board_dim):
                tile_radius = base_tile_radius
                is_hovered_path = (self.hovered_piece_pos == (r, c))
                if is_hovered_path:
                    scale = 1.08
                    tile_radius = int(base_tile_radius * scale)

                center = self.get_coord_from_row_col(r, c)
                hexagon = self.create_hexagon_polygon(center, tile_radius)

                # 绘制阴影
                shadow_center = center + QPoint(shadow_offset, shadow_offset)
                shadow_hexagon = self.create_hexagon_polygon(shadow_center, tile_radius)
                painter.setBrush(shadow_color)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(shadow_hexagon)

                # 绘制六边形背景
                painter.setBrush(QColor("white"))
                painter.drawPolygon(hexagon)

                # 绘制外部边界线
                points = [hexagon.point(i) for i in range(6)]

                # 根据你的要求，绘制顶部和底部的边界线（红色）
                is_top_row = (r == 0)
                is_bottom_row = (r == self.board_dim - 1)
                if is_top_row:
                    painter.setPen(red_pen)
                    painter.drawLine(points[4], points[3])
                    painter.drawLine(points[4], points[5])
                if is_bottom_row:
                    painter.setPen(red_pen)
                    painter.drawLine(points[1], points[2])
                    painter.drawLine(points[1], points[0])

                # 根据你的要求，绘制左右的边界线（蓝色）
                is_left_col = (c == 0)
                is_right_col = (c == self.board_dim - 1)
                if is_left_col:
                    painter.setPen(blue_pen)
                    painter.drawLine(points[2], points[3])
                    painter.drawLine(points[2], points[1])
                if is_right_col:
                    painter.setPen(blue_pen)
                    painter.drawLine(points[4], points[5])
                    painter.drawLine(points[0], points[5])

    def get_coord_from_row_col(self, r: int, c: int) -> QPoint:
        """
        根据棋盘的行列计算绘图中心点坐标，包含行偏移。
        """
        x_offset_for_row = r * self.row_offset_x
        center_x = self.margin + self.hex_width / 2 + c * self.hex_width + x_offset_for_row
        center_y = self.margin + self.grid_size + r * self.grid_size * 1.5
        return QPoint(int(center_x), int(center_y))

    def get_row_col_from_coord(self, x: int, y: int) -> tuple[int | None, int | None]:
        """
        根据像素坐标计算棋盘的行列，包含行偏移。
        此方法需要适应六边形格子的点击检测。
        """
        for r in range(self.board_dim):
            for c in range(self.board_dim):
                center = self.get_coord_from_row_col(r, c)
                base_tile_radius = self.grid_size - self.gap_width // 2
                hexagon = self.create_hexagon_polygon(center, base_tile_radius)

                if hexagon.containsPoint(QPoint(x, y), Qt.FillRule.OddEvenFill):
                    return r, c
        return None, None