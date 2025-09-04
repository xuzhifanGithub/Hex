# 指定 CMake 的最低版本要求
cmake_minimum_required(VERSION 3.10)

# 定义项目名称和版本
project(hex_module LANGUAGES CXX VERSION 1.0)

# 找到 pybind11 库。
# pybind11 提供了 CMake 模块来简化这个过程。
find_package(pybind11 CONFIG REQUIRED)

# 找到 OpenMP 库。
# 这会设置 OpenMP 相关的变量，如 OpenMP_CXX_FLAGS。
find_package(OpenMP REQUIRED)

# 添加你的源代码文件。
# 假设你的所有 C++ 代码（类、函数、pybind11 封装）都在 hex_wrapper.cpp 文件中。
set(SOURCE_FILES
    cmcts.cpp
)

# 使用 pybind11_add_module 宏来创建 Python 模块。
# 这个宏会自动处理许多编译和链接细节，比如正确的编译器标志。
pybind11_add_module(hex_module ${SOURCE_FILES})

# 链接 OpenMP 库。
# target_link_libraries() 命令将指定的库链接到你的目标（这里是 hex_module）。
# PRIVATE 关键字表示这个库只被 hex_module 内部使用，不暴露给其他依赖它的目标。
# OpenMP::OpenMP_CXX 是 OpenMP 模块提供的接口目标，包含了所有必要的链接器标志和库。
target_link_libraries(hex_module PRIVATE OpenMP::OpenMP_CXX)