#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <random>
#include <algorithm>
#include <vector>
#include <ctime>
#include <iostream>
#include <omp.h>
#include <map>
#include <io.h>
#include <direct.h>
#include <sstream>

using namespace std;

const int dx4[] = {-1, 0, 1, 0};
const int dy4[] = {0, 1, 0, -1};
const int dx6[] = {-1, -1, 0, 0, 1, 1};
const int dy6[] = {0, 1, -1, 1, -1, 0};

struct POS {
    int posX;
    int posY;
};

struct MoveValue {
    int x;
    int y;
    double value;
};

struct COMP {
    bool operator()(const MoveValue& a, const MoveValue& b) {
        if (a.value > b.value) {
            return true;
        } else if (a.value == b.value && a.x < b.x) {
            return true;
        } else {
            return false;
        }
    }
};

struct UCTNode {
    int x;
    int y;
    int side;
    int win;
    int attempt;
    double r;

    UCTNode* parent;
    vector<UCTNode*> vecNodes;
};

// ===========================================
// HEX 类封装所有逻辑
// ===========================================
class HEX {
public:
    // 构造函数
    HEX(const int size, int** initialBoard)
        : BOARD_SIZE(size),
          RED_SIDE(1),
          BLUE_SIDE(-1),
          EMPTY_POS(0),
          UCT_C(0.5),
          uctWinPro(-1.0),
          maxAtp(0) {
        hexBoard = (int**)malloc(sizeof(int*) * BOARD_SIZE);
        for (int i = 0; i < BOARD_SIZE; i++) {
            hexBoard[i] = (int*)malloc(sizeof(int) * BOARD_SIZE);
            memcpy(hexBoard[i], initialBoard[i], sizeof(int) * BOARD_SIZE);
        }
    }


    // 析构函数
    ~HEX() {
        if (hexBoard) {
            for (int i = 0; i < BOARD_SIZE; i++) {
                if (hexBoard[i]) {
                    free(hexBoard[i]);
                }
            }
            free(hexBoard);
        }
    }

    // UCT算法主函数
    int uctAll(int moveSide, double time) {
        UCTNode* uctTree = new UCTNode;
        int bestPos = -1;

        int** tempBoard = (int**)malloc(sizeof(int*) * BOARD_SIZE);
        for (int i = 0; i < BOARD_SIZE; i++) {
            tempBoard[i] = (int*)malloc(sizeof(int) * BOARD_SIZE);
            memcpy(tempBoard[i], hexBoard[i], sizeof(int) * BOARD_SIZE);
        }

        uctInit(uctTree, moveSide);
        clock_t startTime = clock();

        while (1) {
            for (int i = 0; i < BOARD_SIZE; i++) {
                memcpy(tempBoard[i], hexBoard[i], sizeof(int) * BOARD_SIZE);
            }

            UCTNode* selectNode = uctSelect(uctTree, tempBoard);
            uctExpand(selectNode, tempBoard);

            clock_t endTime = clock();
            if ((double)(endTime - startTime) / CLOCKS_PER_SEC > time) {
                double uctWinPro = 0;
                UCTNode* bestNode = uctTree->vecNodes[0];

                for (size_t i = 0; i < uctTree->vecNodes.size(); i++) {
                    if (uctTree->vecNodes[i]->attempt > bestNode->attempt) {
                        bestNode = uctTree->vecNodes[i];
                    }
                }

                uctWinPro = (double)(bestNode->win + bestNode->attempt) / 2 / bestNode->attempt * 100;
                bestPos = bestNode->x * BOARD_SIZE + bestNode->y;
                hexBoard[bestNode->x][bestNode->y] = moveSide;
                HEX::uctWinPro = uctWinPro;
                HEX::maxAtp = uctTree->attempt;

                deleteRoot(uctTree);
                break;
            }
        }

        for (int i = 0; i < BOARD_SIZE; i++) {
            free(tempBoard[i]);
        }
        free(tempBoard);

        return bestPos;
    }

    double displayBestNodeWinPro(){ return HEX::uctWinPro;}
    double displayMaxAttempt(){ return HEX::maxAtp;}




private:
    // 成员变量
    const int BOARD_SIZE;
    const int RED_SIDE;
    const int BLUE_SIDE;
    const int EMPTY_POS;
    const double UCT_C;
    int** hexBoard;
    double uctWinPro;
    int maxAtp;

    // ===================== 内部函数 =====================
    void initBoard(int** board) const {
        for (int i = 0; i < BOARD_SIZE; i++) {
            memset(board[i], EMPTY_POS, sizeof(int) * BOARD_SIZE);
        }
    }

    bool isRedWin(int** board) const {
        bool isUpRed = false;
        for (int j = 0; j < BOARD_SIZE; j++) {
            if (board[0][j] == RED_SIDE) {
                isUpRed = true;
                break;
            }
        }
        if (!isUpRed) return false;

        bool** used = (bool**)malloc(sizeof(bool*) * BOARD_SIZE);
        for (int i = 0; i < BOARD_SIZE; i++) {
            used[i] = (bool*)malloc(sizeof(bool) * BOARD_SIZE);
            memset(used[i], false, sizeof(bool) * BOARD_SIZE);
        }

        bool isWin = false;
        for (int j = 0; j < BOARD_SIZE; j++) {
            if (board[0][j] == RED_SIDE) {
                isWin = isRedWinCheck(board, 0, j, used);
                if (isWin) break;
            }
        }
        for (int i = 0; i < BOARD_SIZE; i++) free(used[i]);
        free(used);
        return isWin;
    }

    bool isRedWinCheck(int** board, int lastX, int lastY, bool** used) const {
        if (lastX == BOARD_SIZE - 1) return true;
        used[lastX][lastY] = true;
        for (int i = 0; i < 6; i++) {
            int x = lastX + dx6[i];
            int y = lastY + dy6[i];
            if (x >= 0 && x < BOARD_SIZE && y >= 0 && y < BOARD_SIZE &&
                board[x][y] == RED_SIDE && !used[x][y]) {
                if (isRedWinCheck(board, x, y, used)) return true;
            }
        }
        return false;
    }

    bool isBlueWin(int** board) const {
        bool isLeftBlue = false;
        for (int i = 0; i < BOARD_SIZE; i++) {
            if (board[i][0] == BLUE_SIDE) {
                isLeftBlue = true;
                break;
            }
        }
        if (!isLeftBlue) return false;

        bool** used = (bool**)malloc(sizeof(bool*) * BOARD_SIZE);
        for (int i = 0; i < BOARD_SIZE; i++) {
            used[i] = (bool*)malloc(sizeof(bool) * BOARD_SIZE);
            memset(used[i], false, sizeof(bool) * BOARD_SIZE);
        }

        bool isWin = false;
        for (int i = 0; i < BOARD_SIZE; i++) {
            if (board[i][0] == BLUE_SIDE) {
                isWin = isBlueWinCheck(board, i, 0, used);
                if (isWin) break;
            }
        }
        for (int i = 0; i < BOARD_SIZE; i++) free(used[i]);
        free(used);
        return isWin;
    }

    bool isBlueWinCheck(int** board, int lastX, int lastY, bool** used) const {
        if (lastY == BOARD_SIZE - 1) return true;
        used[lastX][lastY] = true;
        for (int i = 0; i < 6; i++) {
            int x = lastX + dx6[i];
            int y = lastY + dy6[i];
            if (x >= 0 && x < BOARD_SIZE && y >= 0 && y < BOARD_SIZE &&
                board[x][y] == BLUE_SIDE && !used[x][y]) {
                if (isBlueWinCheck(board, x, y, used)) return true;
            }
        }
        return false;
    }

    bool isSideWin(int** board, int moveSide) const {
        return (moveSide == RED_SIDE) ? isRedWin(board) : isBlueWin(board);
    }

    vector<int> generateSideMovePos(int** board) const {
        vector<int> vecEmptyPos;
        for (int i = 0; i < BOARD_SIZE; i++) {
            for (int j = 0; j < BOARD_SIZE; j++) {
                if (board[i][j] == EMPTY_POS) {
                    vecEmptyPos.push_back(i * BOARD_SIZE + j);
                }
            }
        }
        return vecEmptyPos;
    }

    void uctInit(UCTNode* uctRoot, int moveSide) const {
        uctRoot->x = -1;
        uctRoot->y = -1;
        uctRoot->side = -moveSide;
        uctRoot->r = 0;
        uctRoot->win = 0;
        uctRoot->attempt = 0;
        uctRoot->parent = NULL;
    }

    UCTNode* uctSelect(UCTNode* node, int** board) const {
        if (node->vecNodes.empty()) return node;

        UCTNode* currentPtr = node->vecNodes[0];
        double bestR = uctGetR(currentPtr);

        for (size_t i = 1; i < node->vecNodes.size(); i++) {
            double tempR = uctGetR(node->vecNodes[i]);
            node->vecNodes[i]->r = tempR;
            if (tempR > bestR) {
                bestR = tempR;
                currentPtr = node->vecNodes[i];
            }
        }

        board[currentPtr->x][currentPtr->y] = currentPtr->side;
        return uctSelect(currentPtr, board);
    }

    void uctExpand(UCTNode* node, int** board) const {
        int moveSide = -node->side;
        if (isSideWin(board, -moveSide)) {
            uctBackPropagation(node, 1);
            return;
        }

        if (node->attempt < 50) {
            int simResult = uctSimulate(node, board, -moveSide);
            if (simResult == -moveSide) {
                uctBackPropagation(node, 1);
            } else {
                uctBackPropagation(node, -1);
            }
            return;
        }

        for (int i = 0; i < BOARD_SIZE; i++) {
            for (int j = 0; j < BOARD_SIZE; j++) {
                if (!board[i][j]) {
                    UCTNode* newNode = new UCTNode;
                    newNode->x = i;
                    newNode->y = j;
                    newNode->parent = node;
                    newNode->side = node->side * -1;
                    newNode->attempt = 1;
                    newNode->win = 1;
                    node->vecNodes.push_back(newNode);
                }
            }
        }
    }

    double uctGetR(UCTNode* node) const {
        double pro = (double)node->win / node->attempt;
        double explore = UCT_C * (double)sqrt(log(node->parent->attempt) / node->attempt);
        return pro + explore;
    }

//    // 检查棋盘上是否有某一方形成双桥缺口，如果有就填充
//    void fillExistingDoubleBridge(int** board, int side) {
//        for (int r = 0; r < BOARD_SIZE - 1; r++) {
//            for (int c = 0; c < BOARD_SIZE - 1; c++) {
//                // 检查形状1: (r,c) 和 (r+1,c+1) 斜对角
//                if (board[r][c] == side && board[r+1][c+1] == side) {
//                    // 缺口 (r, c+1) 和 (r+1, c)
//                    if (board[r][c+1] == EMPTY_POS && board[r+1][c] == EMPTY_POS) {
//                        board[r][c+1] = side;
//                        board[r+1][c] = side;
//                    }
//                }
//                // 检查形状2: 反斜对角
//                if (board[r+1][c] == side && board[r][c+1] == side) {
//                    // 缺口 (r,c) 和 (r+1,c+1)
//                    if (board[r][c] == EMPTY_POS && board[r+1][c+1] == EMPTY_POS) {
//                        board[r][c] = side;
//                        board[r+1][c+1] = side;
//                    }
//                }
//            }
//        }
//    }
// 使用统一的对角偏移数组一次循环完成双桥填充
    void fillAllDoubleBridges(int** board)  const {
        // 对角偏移：{dr, dc}，斜对角和反斜对角
        int di[2][2] = {{1, 1}, {1, -1}};

        for (int r = 0; r < BOARD_SIZE - 1; r++) {
            for (int c = 0; c < BOARD_SIZE; c++) {
                int color = board[r][c];
                if (color == EMPTY_POS) continue;

                for (int k = 0; k < 2; k++) {
                    int dr = r + di[k][0];
                    int dc = c + di[k][1];
                    if (dr < 0 || dr >= BOARD_SIZE || dc < 0 || dc >= BOARD_SIZE) continue;

                    if (board[dr][dc] == color) {
                        // 双桥缺口格子
                        int r1 = r, c1 = dc;
                        int r2 = dr, c2 = c;
                        if (board[r1][c1] == EMPTY_POS && board[r2][c2] == EMPTY_POS) {
                            board[r1][c1] = color;
                            board[r2][c2] = color;
                        }
                    }
                }
            }
        }
    }



    int uctSimulate(UCTNode* node, int** board, int beginSide) const {
//        // 如果红方有双桥，先填补
//        fillExistingDoubleBridge(board, RED_SIDE);
//        // 如果蓝方有双桥，先填补
//        fillExistingDoubleBridge(board, BLUE_SIDE);
        fillAllDoubleBridges(board);

        vector<int> vecPos = generateSideMovePos(board);
        random_shuffle(vecPos.begin(), vecPos.end());

        int winner = EMPTY_POS;
        for (size_t i = 0; i < vecPos.size(); i++) {
            board[vecPos[i] / BOARD_SIZE][vecPos[i] % BOARD_SIZE] = beginSide;
            if (isSideWin(board, beginSide)) {
                winner = beginSide;
                break;
            }
            beginSide = -beginSide;
        }
        return winner;
    }

    void uctBackPropagation(UCTNode* node, int isWin) const {
        UCTNode* currentNode = node;
        int winSide = isWin * currentNode->side;

        while (currentNode) {
            currentNode->attempt++;
            if (currentNode->side == winSide) {
                currentNode->win += 1;
            }
            currentNode = currentNode->parent;
        }
    }

    void deleteRoot(UCTNode* node) const {
        if (!node) return;
        for (auto child : node->vecNodes) {
            deleteRoot(child);
        }
        delete node;
    }
};

// ===========================================
// pybind11 封装部分
// ===========================================
namespace py = pybind11;

int** convert_py_list_to_c_array(py::list py_list, int size) {
    int** c_array = new int*[size];
    for (int i = 0; i < size; ++i) {
        py::list inner_list = py_list[i].cast<py::list>();
        c_array[i] = new int[size];
        for (int j = 0; j < size; ++j) {
            c_array[i][j] = inner_list[j].cast<int>();
        }
    }
    return c_array;
}

void cleanup_c_array(int** c_array, int size) {
    for (int i = 0; i < size; ++i) {
        delete[] c_array[i];
    }
    delete[] c_array;
}

PYBIND11_MODULE(hex_module, m) {
    m.doc() = "pybind11 wrapper for the HEX C++ class";

    py::class_<HEX>(m, "CHEX")
        .def(py::init([](int size, py::list initialBoard) {
            int** board = convert_py_list_to_c_array(initialBoard, size);
            HEX* hex_obj = new HEX(size, board);
            cleanup_c_array(board, size);
            return hex_obj;
        }), py::arg("size"), py::arg("initialBoard"))
        .def("cMcts", &HEX::uctAll, py::arg("moveSide"), py::arg("time"))
        .def("display_best_node_win_pro", &HEX::displayBestNodeWinPro)
        .def("displayMaxAttempt", &HEX::displayMaxAttempt)
        .def("__repr__", [](const HEX &a) {
            return "<HEX object>";
        });
}
